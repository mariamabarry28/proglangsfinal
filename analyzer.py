#Semantic Analyzer by Mariama Barry
#This program takes in the parse tree that the Python Lark module builds from a PPL file
#and checks that the program makes sense before anything runs, returning a list of errors.
#It checks the types, the step declarations, the workflows, as well as the expressions,
#utilizing the parser's tree structure and focusing on a class based analysis.
from dataclasses import dataclass   # gives us @dataclass so we do not write __init__ by hand
from lark import Token              # the pieces of text in Lark's tree such as names, numbers and strings

MAX_RETRY = 3                   # retries allowed per step
MAX_TOKEN_LIMIT = 2048          # current token limit, will finalize once confirmed
PRIMITIVES = {"Text", "Int", "Float", "Number", "Bool"}   # the primitive types from the grammar


@dataclass                      # writes the constructor for us so Diagnostic only lists its fields
class Diagnostic:               # one error found by the analyzer
    error_code: str             # short name for the error such as UNKNOWN_FIELD
    message: str                # plain English explanation of the error
    line: int = None            # line in the ppl program, end to end this is the program Gemini wrote and repair sends it back to Gemini
    phase: str = "semantic"     # which checker found it, the parser reports parser

    def __str__(self):          # special name Python calls when printing, must be spelled exactly __str__, self is this error
        where = f" (line {self.line})" if self.line else ""                 # add the line number only if we have one
        return f"[{self.phase}] {self.error_code}{where}: {self.message}"   # prints like [semantic] UNKNOWN_FIELD (line 25) followed by the message


def show(t):                    # t is the type passed in, turns it back into PPL text like Map[List[Text]] for error messages
    if t[0] == "literal":       # t[0] is what kind of type it is, literal means a string literal written in the program like negative
        return "Text"           # a string literal is shown as Text
    if t[0] in ("prim", "named"):                                   # primitive types and declared types are shown by their name
        return t[1]
    if t[0] == "enum":                                              # enums are shown with their allowed values
        return "enum(" + ", ".join(f'"{v}"' for v in t[1]) + ")"
    return {"list": "List", "map": "Map", "optional": "Optional"}[t[0]] + f"[{show(t[1])}]"   # grouped types show what is inside them


class SemanticAnalyzer:         # the analyzer class, self is the one analyzer object running and reaches its member functions and data
    def analyze(self, tree):    # starting point that analyzes the tree and returns the list of errors, an empty list means VERIFIED
        self.errors = []        # list of every problem found
        self.types = {}         # dictionary of each type name and its fields, like TicketAnalysis has sentiment and urgency
        self.steps = {}         # dictionary of each step name and its input and output types
        decls = tree.children   # children comes from Lark, these are every type, step and workflow in the program

        for d in decls:                         # register type names first so declarations can appear in any order
            if d.data == "type_decl":           # data comes from Lark, it is the grammar rule this node matched
                self.types[str(d.children[0])] = {}
        for d in decls:
            if d.data == "type_decl":
                self.check_type(d)              # member function defined further down in this class
        for d in decls:
            if d.data == "step_decl":
                self.check_step(d)              # member function defined further down in this class
        for d in decls:                         # workflows go last because they use the types and steps recorded above
            if d.data == "workflow_decl":
                self.check_workflow(d)          # member function defined further down in this class
        return self.errors                      # an empty list means VERIFIED

    def error(self, code, message, node):       # records one problem as a Diagnostic in self.errors
        tok = node if isinstance(node, Token) else next(node.scan_values(lambda v: isinstance(v, Token)), None)   # first piece of text in the node, used for its line number
        self.errors.append(Diagnostic(code, message, getattr(tok, "line", None)))   # analyze returns this list at the end

    # Types are stored as pairs, the first part says what kind of type it is
    # Examples are ("prim", "Text"), ("named", "Summary"), ("list", T), ("map", T), ("optional", T), ("enum", ("a", "b"))
    def resolve(self, node):    # turns a type written in the ppl program into the analyzer's pair
        if isinstance(node, Token):             # a single word such as Text or TicketAnalysis
            name = str(node)
            if name in PRIMITIVES:              # a primitive type such as Text or Number
                return ("prim", name)
            if name in self.types:              # a type declared in the program
                return ("named", name)
            self.error("UNKNOWN_TYPE", f"Type '{name}' is not declared.", node)   # the name is not a primitive and was never declared
            return None
        if node.data == "enum_type":            # enum keeps its allowed values without the quotes
            return ("enum", tuple(str(s)[1:-1] for s in node.children))
        inner = self.resolve(node.children[0])  # List, Map and Optional are grouped types, so resolve what is inside first
        kind = {"list_type": "list", "map_type": "map", "optional_type": "optional"}[node.data]
        return (kind, inner) if inner else None

    def check_type(self, d):                    # records each field of a type declaration and its type
        fields = d.children[1:]                 # field names and types alternate, name then type
        self.types[str(d.children[0])] = {
            str(n): self.resolve(t) for n, t in zip(fields[0::2], fields[1::2])}

    # Steps
    def check_step(self, d):                    # checks one step declaration, which is one call to Gemini
        name = str(d.children[0])               # the step's name
        params = [p for p in d.children[1:-4] if p is not None]   # the step's inputs, Lark puts None when there are none
        return_type, prompt, retry, token_limit = d.children[-4:]  # retry and token_limit are None when left out

        if retry is not None and int(retry.children[0]) > MAX_RETRY:               # retry must stay within the cap
            self.error("RETRY_LIMIT_EXCEEDED",
                       f"Step '{name}' asks for {retry.children[0]} retries (max {MAX_RETRY}).", retry)
        if token_limit is not None and int(token_limit.children[0]) > MAX_TOKEN_LIMIT:   # token_limit must stay within the cap
            self.error("TOKEN_LIMIT_EXCEEDED",
                       f"Step '{name}' asks for {token_limit.children[0]} tokens (max {MAX_TOKEN_LIMIT}).",
                       token_limit)

        self.steps[name] = ([self.resolve(p.children[1]) for p in params], self.resolve(return_type))   # save its input types and output type

    # Workflows
    def check_workflow(self, d):                # checks one workflow, the order the steps run in
        params = [p for p in d.children[1:-2] if p is not None]   # the workflow's inputs
        self.return_type = self.resolve(d.children[-2])           # the type the workflow promises to return
        scope = {str(p.children[0]): self.resolve(p.children[1]) for p in params}   # variables that exist so far, starting with the inputs
        self.check_block(d.children[-1], scope)

    def check_block(self, block, scope):        # checks the statements inside braces in order
        scope = dict(scope)                     # variables made in a block stay in that block
        for stmt in block.children:
            if stmt.data == "let_stmt":         # let saves a step's result in a new variable
                scope[str(stmt.children[0])] = self.expr(stmt.children[1], scope)
            elif stmt.data == "if_stmt":        # if checks its condition, then both branches
                cond, then_block, else_block = stmt.children
                self.expr(cond, scope)
                self.check_block(then_block, scope)
                if else_block is not None:      # else is optional
                    self.check_block(else_block, scope)
            elif stmt.data == "return_stmt":    # return must give back the type the workflow promised
                t = self.expr(stmt.children[0], scope)
                if not self.fits(t, self.return_type):
                    self.error("TYPE_MISMATCH", f"Workflow must return {show(self.return_type)}, "
                               f"but this returns {show(t)}.", stmt)

    # Expressions, each returns the expression's type or None if unknown
    def expr(self, node, scope):
        if isinstance(node, Token):             # a single piece of text
            if node.type == "STRING":           # a string literal like "negative"
                return ("literal", str(node)[1:-1])
            if node.type in ("NUMBER", "INT"):  # a number, Float if it has a decimal point
                return ("prim", "Float" if "." in node else "Int")
            if str(node) not in scope:          # otherwise it is a variable, which must already exist
                self.error("UNDEFINED_VARIABLE", f"Variable '{node}' is used before it is assigned.", node)
                return None
            return scope[str(node)]

        if node.data == "call":                 # a call to a step
            return self.call(node, scope)
        if node.data == "field_access":         # dot notation like analysis.sentiment
            return self.field_access(node, scope)
        if node.data == "comparison":           # a comparison like analysis.sentiment == "negative"
            left, op, right = node.children
            self.check_enum(self.expr(left, scope), self.expr(right, scope), node)
        else:                                   # and, or, not
            for child in node.children:
                self.expr(child, scope)
        return ("prim", "Bool")                 # comparisons and and, or, not give true or false

    def call(self, node, scope):                # checks a call to a step and returns the step's output type
        name = str(node.children[0])
        args = [a for a in node.children[1:] if a is not None]   # the values passed in
        if name not in self.steps:              # the step must be declared
            self.error("UNDEFINED_STEP", f"Step '{name}' is not declared.", node)
            return None
        param_types, return_type = self.steps[name]
        if len(args) != len(param_types):       # the number of values must match the step's inputs
            self.error("ARG_COUNT_MISMATCH",
                       f"Step '{name}' takes {len(param_types)} argument(s), got {len(args)}.", node)
        for arg, expected in zip(args, param_types):   # each value must fit the input it goes into
            t = self.expr(arg, scope)
            if not self.fits(t, expected):
                self.error("TYPE_MISMATCH", f"'{name}' expects {show(expected)}, got {show(t)}.", arg)
        return return_type

    def field_access(self, node, scope):        # checks dot notation and returns the field's type
        base, *fields = node.children           # the variable, then each field after a dot
        t = self.expr(base, scope)
        for f in fields:
            if t is None:                       # an earlier problem was already reported
                return None
            record = self.types.get(t[1], {}) if t[0] == "named" else {}   # only declared types have fields
            if str(f) not in record:            # the field must exist on that type
                self.error("UNKNOWN_FIELD", f"'{show(t)}' has no field '{f}'.", f)
                return None
            t = record[str(f)]
        return t

    def check_enum(self, a, b, node):           # in a comparison, a string compared to an enum must be one of its allowed values
        for enum_t, lit in ((a, b), (b, a)):    # check both orders, enum on the left or on the right
            if enum_t and lit and enum_t[0] == "enum" and lit[0] == "literal" and lit[1] not in enum_t[1]:
                self.error("INVALID_ENUM_VALUE",
                           f'"{lit[1]}" is not one of {list(enum_t[1])}.', node)

    def fits(self, actual, expected):           # can a value of type actual be used where expected is required
        if actual is None or expected is None or actual == expected:   # same type fits, and unknown types were already reported
            return True
        if actual[0] == "literal":              # a string literal fits Text, or an enum that lists it
            return expected == ("prim", "Text") or (expected[0] == "enum" and actual[1] in expected[1])
        if expected[0] == "optional":           # Optional accepts the type inside it
            return self.fits(actual, expected[1])
        if expected == ("prim", "Number"):      # Number accepts Int and Float
            return actual in (("prim", "Int"), ("prim", "Float"))
        if expected == ("prim", "Text"):        # Text accepts an enum value, since every enum value is text
            return actual[0] == "enum"
        return False                            # anything else does not fit, so the caller reports TYPE_MISMATCH
