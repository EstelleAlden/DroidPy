"""Strict zero-dependency fallback for Frostwork's browser backend.

Used only when html5lib / cssselect2 / elementpath are not installed.

Design rule: a fallback may be *less capable* than the real backends, but it
must never be *silently wrong*. Anything outside the documented subset raises
``UnsupportedSelector`` instead of being ignored, so a scraper fails loudly
rather than returning shifted or empty columns.

Supported HTML: a practical subset of the HTML5 tree-construction rules
(single <html>/<head>/<body>, void elements, implied end tags for p, li, dt, dd,
option, optgroup, tr, td, th, thead, tbody, tfoot, implied <tbody>/<tr>).
It is not a full HTML5 parser: no adoption agency algorithm, no foster
parenting, no foreign-content (SVG/MathML) rules.

Supported CSS: type, ``*``, ``.class``, ``#id``, ``[attr]`` with ``= ~= |= ^= $= *=``
(optional ``i`` flag), combinators `` `` ``>`` ``+`` ``~``, selector lists with
``,``, and the pseudo-classes :first-child :last-child :only-child
:first-of-type :last-of-type :only-of-type :nth-child() :nth-last-child()
:nth-of-type() :nth-last-of-type() :empty :root and :not(<simple selectors>).

Supported XPath: location paths of ``/``, ``//`` steps with a name test or ``*``
and the predicates ``[N]``, ``[last()]``, ``[@a]``, ``[@a='v']``, ``[@a!='v']``,
``[contains(@a,'v')]``, ``[starts-with(@a,'v')]``; an optional terminal
``/text()`` or ``/@attr`` step is accepted by :func:`parse_xpath`.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

from . import UnsupportedSelector

# ---------------------------------------------------------------------------
# HTML parsing
# ---------------------------------------------------------------------------

_VOID = frozenset(
    "area base basefont bgsound br col embed frame hr img input keygen link meta "
    "param source track wbr".split()
)
_HEAD_TAGS = frozenset("base basefont bgsound link meta noscript script style template title".split())
_P_CLOSERS = frozenset(
    "address article aside blockquote center details dialog dir div dl dd dt "
    "fieldset figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr li "
    "listing main menu nav ol p plaintext pre search section summary table ul xmp".split()
)
_HEADINGS = frozenset(("h1", "h2", "h3", "h4", "h5", "h6"))
_SCOPE_BARRIERS = frozenset(
    ("applet", "caption", "html", "table", "td", "th", "marquee", "object", "template",
     "button", "body", "head")
)
_END_BARRIERS = frozenset(("applet", "caption", "html", "table", "td", "th", "marquee",
                           "object", "template", "body", "head"))
_SECTION = frozenset(("thead", "tbody", "tfoot"))
_TABLE_PARTS = frozenset(("tbody", "thead", "tfoot", "tr", "td", "th", "caption", "colgroup"))
_TABLE_SCOPE_ROOTS = frozenset(("html", "body", "head", "template"))
_PRE_LIKE = frozenset(("pre", "textarea", "listing"))


class _TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = ET.Element("html")
        self.head = None
        self.body = None
        self.stack = [self.root]
        self._skip_newline = False

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _attrs(attrs):
        out = {}
        for key, value in attrs:
            if key not in out:  # HTML: the first duplicate attribute wins
                out[key] = value or ""
        return out

    def _top(self):
        return self.stack[-1].tag

    def _close_until(self, names, barriers=_SCOPE_BARRIERS):
        """Pop up to and including the nearest open element in *names*, unless a
        scope barrier is hit first."""
        for index in range(len(self.stack) - 1, 0, -1):
            tag = self.stack[index].tag
            if tag in names:
                del self.stack[index:]
                return True
            if tag in barriers:
                return False
        return False

    def _ensure_head(self):
        if self.head is None:
            self.head = ET.SubElement(self.root, "head")
        if self.body is None and self.stack[-1] is self.root:
            self.stack.append(self.head)

    def _ensure_body(self):
        if self.body is None:
            if self.head is not None and self.head in self.stack:
                del self.stack[self.stack.index(self.head):]
            self.body = ET.SubElement(self.root, "body")
        top = self.stack[-1]
        if top is self.root or top is self.head:
            self.stack = [self.root, self.body]

    def _push(self, tag, attrs):
        element = ET.SubElement(self.stack[-1], tag, self._attrs(attrs))
        self.stack.append(element)
        return element

    # -- HTMLParser callbacks ---------------------------------------------
    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        self._skip_newline = False
        if tag == "html":
            for key, value in self._attrs(attrs).items():
                self.root.attrib.setdefault(key, value)
            return
        if tag == "head":
            if self.head is None and self.body is None:
                self.head = ET.SubElement(self.root, "head", self._attrs(attrs))
                self.stack = [self.root, self.head]
            return
        if tag == "body":
            if self.body is None:
                self._ensure_body()
                self.body.attrib.update(self._attrs(attrs))
            else:
                for key, value in self._attrs(attrs).items():
                    self.body.attrib.setdefault(key, value)
            return
        top = self.stack[-1]
        if top is self.root or top is self.head:
            if tag in _HEAD_TAGS and self.body is None:
                self._ensure_head()
            else:
                self._ensure_body()
        self._implied_end_tags(tag)
        if tag == "tr" or tag in ("td", "th"):
            self._implied_table_parts(tag)
        element = self._push(tag, attrs)
        if tag in _VOID:
            self.stack.pop()
        elif tag in _PRE_LIKE:
            self._skip_newline = True
        return element

    def handle_startendtag(self, tag, attrs):
        # HTML ignores the trailing slash on non-void elements: <div/> opens a div.
        self.handle_starttag(tag, attrs)

    def _implied_end_tags(self, tag):
        if tag in _P_CLOSERS:
            self._close_until(("p",), _SCOPE_BARRIERS)
        if tag in _HEADINGS and self._top() in _HEADINGS:
            self.stack.pop()
        if tag == "li":
            self._close_until(("li",), frozenset(("ul", "ol", "menu")) | _SCOPE_BARRIERS)
        elif tag in ("dd", "dt"):
            self._close_until(("dd", "dt"), frozenset(("dl",)) | _SCOPE_BARRIERS)
        elif tag == "option":
            self._close_until(("option",), frozenset(("select", "datalist")) | _SCOPE_BARRIERS)
        elif tag == "optgroup":
            self._close_until(("option",), frozenset(("select", "datalist")) | _SCOPE_BARRIERS)
            self._close_until(("optgroup",), frozenset(("select", "datalist")) | _SCOPE_BARRIERS)
        elif tag in _SECTION:
            self._close_until(("thead", "tbody", "tfoot"), frozenset(("table",)))
        elif tag == "tr":
            self._close_until(("tr",), frozenset(("table", "thead", "tbody", "tfoot")))
        elif tag in ("td", "th"):
            self._close_until(("td", "th"), frozenset(("tr", "table")))
        elif tag in ("caption", "colgroup"):
            self._close_until(("caption", "colgroup"), frozenset(("table",)))

    def _implied_table_parts(self, tag):
        top = self._top()
        if tag == "tr" and top == "table":
            self._push("tbody", ())
        elif tag in ("td", "th"):
            if top == "table":
                self._push("tbody", ())
                top = "tbody"
            if top in _SECTION:
                self._push("tr", ())

    def handle_endtag(self, tag):
        tag = tag.lower()
        self._skip_newline = False
        if tag == "head":
            if self.head is not None and self.head in self.stack:
                del self.stack[self.stack.index(self.head):]
            return
        if tag in ("html", "body", "br"):
            return  # content after </body> / </html> still belongs to the body
        if tag == "table":
            barriers = _TABLE_SCOPE_ROOTS
        elif tag in _TABLE_PARTS:
            barriers = _TABLE_SCOPE_ROOTS | {"table"}
        else:
            barriers = _END_BARRIERS
        for index in range(len(self.stack) - 1, 0, -1):
            current = self.stack[index].tag
            if current == tag:
                del self.stack[index:]
                return
            if current in barriers:
                return  # a stray end tag must not close elements outside this scope

    def handle_data(self, data):
        if not data:
            return
        if self._skip_newline:
            self._skip_newline = False
            if data.startswith("\n"):
                data = data[1:]
                if not data:
                    return
        top = self.stack[-1]
        if top is self.root or top is self.head:
            if not data.strip():
                return  # inter-element whitespace outside <body> is dropped
            self._ensure_body()
            top = self.stack[-1]
        if len(top):
            last = top[-1]
            last.tail = (last.tail or "") + data
        else:
            top.text = (top.text or "") + data

    # comments, doctype, processing instructions and CDATA are intentionally dropped
    def handle_comment(self, data):
        pass

    def handle_decl(self, decl):
        pass

    def handle_pi(self, data):
        pass

    def unknown_decl(self, data):
        pass


def parse_html(source):
    """Parse *source* into an ``xml.etree`` tree and return the ``<html>`` element."""
    builder = _TreeBuilder()
    builder.feed(source if isinstance(source, str) else str(source))
    builder.close()
    return builder.root


# ---------------------------------------------------------------------------
# Tree helpers
# ---------------------------------------------------------------------------

def _is_el(node):
    return isinstance(getattr(node, "tag", None), str)


def _element_children(node):
    return [child for child in node if _is_el(child)]


class _Context:
    """Parent links and sibling positions, built in a single pass."""

    def __init__(self, root):
        self.root = root
        self.parent = {}
        self.index = {}      # id -> 1-based position among element siblings
        self.count = {}      # id -> number of element siblings
        self.tindex = {}     # id -> 1-based position among same-type siblings
        self.tcount = {}
        self.order = {}
        self.elements = []
        stack = [root]
        while stack:
            node = stack.pop()
            self.order[id(node)] = len(self.elements)
            self.elements.append(node)
            kids = _element_children(node)
            seen = {}
            for position, child in enumerate(kids, 1):
                self.parent[id(child)] = node
                self.index[id(child)] = position
                self.count[id(child)] = len(kids)
                name = child.tag.lower()
                seen[name] = seen.get(name, 0) + 1
                self.tindex[id(child)] = seen[name]
            for child in kids:
                self.tcount[id(child)] = seen[child.tag.lower()]
            stack.extend(reversed(kids))

    def siblings(self, element):
        parent = self.parent.get(id(element))
        return _element_children(parent) if parent is not None else [element]


# ---------------------------------------------------------------------------
# CSS selectors
# ---------------------------------------------------------------------------

_IDENT = re.compile(r"(?:-?[^\W\d]|--)[\w-]*")
_NTH = re.compile(
    r"^\s*(?:(?P<odd>odd)|(?P<even>even)|(?P<int>[+-]?\d+)|"
    r"(?P<a>[+-]?\d*)n(?:\s*(?P<sign>[+-])\s*(?P<b>\d+))?)\s*$",
    re.I,
)
_STRUCTURAL = frozenset((
    "first-child", "last-child", "only-child", "first-of-type", "last-of-type",
    "only-of-type", "empty", "root",
))
_NTH_PSEUDOS = frozenset(("nth-child", "nth-last-child", "nth-of-type", "nth-last-of-type"))
_ATTR_OPS = ("~=", "|=", "^=", "$=", "*=", "=")
_CSS_SPACE = " \t\r\n\f"


class _Compound:
    __slots__ = ("tag", "ids", "classes", "attrs", "pseudos")

    def __init__(self):
        self.tag = None
        self.ids = []
        self.classes = []
        self.attrs = []     # (name, op, value, ignore_case)
        self.pseudos = []   # (name, arg)


class _CssParser:
    def __init__(self, text):
        self.s = text
        self.i = 0
        self.n = len(text)

    def fail(self, message):
        raise UnsupportedSelector(f"{message} in CSS selector {self.s!r}")

    def peek(self):
        return self.s[self.i] if self.i < self.n else ""

    def skip_space(self):
        start = self.i
        while self.i < self.n and self.s[self.i] in _CSS_SPACE:
            self.i += 1
        return self.i > start

    def ident(self):
        if self.peek() == "\\":
            self.fail("escape sequences are not supported")
        match = _IDENT.match(self.s, self.i)
        if not match:
            self.fail(f"expected an identifier at position {self.i}")
        self.i = match.end()
        return match.group(0)

    def parse_list(self, allow_combinators=True):
        chains = []
        self.skip_space()
        while True:
            chain = [(None, self.parse_compound())]
            while True:
                had_space = self.skip_space()
                char = self.peek()
                if not char or char == ",":
                    break
                if char in ">+~":
                    if not allow_combinators:
                        self.fail("combinators are not supported inside :not()")
                    self.i += 1
                    self.skip_space()
                    combinator = char
                elif had_space and allow_combinators:
                    combinator = " "
                else:
                    self.fail(f"unexpected {char!r} at position {self.i}")
                chain.append((combinator, self.parse_compound()))
            chains.append(chain)
            if not self.peek():
                return chains
            self.i += 1  # the comma
            self.skip_space()

    def parse_compound(self):
        compound = _Compound()
        start = self.i
        char = self.peek()
        if char == "*":
            compound.tag = "*"
            self.i += 1
        elif char and (char.isalpha() or char in "_-" or ord(char) > 127):
            compound.tag = self.ident().lower()
        while True:
            char = self.peek()
            if char == "#":
                self.i += 1
                compound.ids.append(self.ident())
            elif char == ".":
                self.i += 1
                compound.classes.append(self.ident())
            elif char == "[":
                compound.attrs.append(self.parse_attribute())
            elif char == ":":
                self.i += 1
                if self.peek() == ":":
                    self.fail("pseudo-elements are not supported")
                compound.pseudos.append(self.parse_pseudo())
            else:
                break
        if self.i == start:
            self.fail(f"expected a selector at position {self.i}")
        return compound

    def parse_attribute(self):
        self.i += 1  # [
        self.skip_space()
        name = self.ident().lower()
        self.skip_space()
        if self.peek() == "]":
            self.i += 1
            return (name, None, None, False)
        op = next((candidate for candidate in _ATTR_OPS if self.s.startswith(candidate, self.i)), None)
        if op is None:
            self.fail(f"unsupported attribute operator at position {self.i}")
        self.i += len(op)
        self.skip_space()
        quote = self.peek()
        if quote in ("'", '"'):
            end = self.s.find(quote, self.i + 1)
            if end < 0:
                self.fail("unterminated string")
            value = self.s[self.i + 1:end]
            self.i = end + 1
        else:
            match = re.compile(r"[^\s\]'\"]+").match(self.s, self.i)
            if not match:
                self.fail("expected an attribute value")
            value = match.group(0)
            self.i = match.end()
        if "\\" in value:
            self.fail("escape sequences are not supported")
        self.skip_space()
        ignore_case = False
        if self.peek() in ("i", "I", "s", "S"):
            ignore_case = self.peek() in ("i", "I")
            self.i += 1
            self.skip_space()
        if self.peek() != "]":
            self.fail(f"expected ']' at position {self.i}")
        self.i += 1
        return (name, op, value, ignore_case)

    def parse_pseudo(self):
        name = self.ident().lower()
        argument = None
        if self.peek() == "(":
            depth = 0
            start = self.i + 1
            while self.i < self.n:
                char = self.s[self.i]
                if char in "'\"":
                    end = self.s.find(char, self.i + 1)
                    if end < 0:
                        self.fail("unterminated string")
                    self.i = end
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        break
                self.i += 1
            if depth != 0:
                self.fail("unbalanced parentheses")
            argument = self.s[start:self.i]
            self.i += 1
        if name in _STRUCTURAL:
            if argument is not None:
                self.fail(f":{name} does not take an argument")
            return (name, None)
        if name in _NTH_PSEUDOS:
            if argument is None:
                self.fail(f":{name}() needs an argument")
            return (name, _parse_nth(argument, self))
        if name == "not":
            if not argument or not argument.strip():
                self.fail(":not() needs an argument")
            inner = _CssParser(argument)
            return (name, [chain[0][1] for chain in inner.parse_list(allow_combinators=False)])
        self.fail(f"pseudo-class :{name} is not supported by the zero-dependency fallback")


def _parse_nth(text, parser):
    match = _NTH.match(text)
    if not match:
        parser.fail(f"invalid nth expression {text!r}")
    if match.group("odd"):
        return (2, 1)
    if match.group("even"):
        return (2, 0)
    if match.group("int") is not None:
        return (0, int(match.group("int")))
    a_text = match.group("a")
    a = -1 if a_text == "-" else 1 if a_text in ("", "+") else int(a_text)
    b = int(match.group("b") or 0)
    if match.group("sign") == "-":
        b = -b
    return (a, b)


def _nth_matches(a_b, position):
    a, b = a_b
    if a == 0:
        return position == b
    difference = position - b
    return difference % a == 0 and difference // a >= 0


def _match_attr(element, spec):
    name, op, value, ignore_case = spec
    actual = element.attrib.get(name)
    if actual is None:
        return False
    if op is None:
        return True
    if ignore_case:
        actual = actual.lower()
        value = value.lower()
    if op == "=":
        return actual == value
    if op == "~=":
        return bool(value) and not re.search(r"\s", value) and value in actual.split()
    if op == "|=":
        return actual == value or actual.startswith(value + "-")
    if not value:
        return False  # ^= $= *= with an empty value never match
    if op == "^=":
        return actual.startswith(value)
    if op == "$=":
        return actual.endswith(value)
    return value in actual  # *=


def _match_compound(element, compound, ctx):
    if compound.tag not in (None, "*") and element.tag.lower() != compound.tag:
        return False
    for ident in compound.ids:
        if element.attrib.get("id") != ident:
            return False
    if compound.classes:
        classes = element.attrib.get("class", "").split()
        if any(name not in classes for name in compound.classes):
            return False
    for spec in compound.attrs:
        if not _match_attr(element, spec):
            return False
    key = id(element)
    for name, argument in compound.pseudos:
        if name == "first-child":
            ok = ctx.index.get(key, 1) == 1
        elif name == "last-child":
            ok = ctx.index.get(key, 1) == ctx.count.get(key, 1)
        elif name == "only-child":
            ok = ctx.count.get(key, 1) == 1
        elif name == "first-of-type":
            ok = ctx.tindex.get(key, 1) == 1
        elif name == "last-of-type":
            ok = ctx.tindex.get(key, 1) == ctx.tcount.get(key, 1)
        elif name == "only-of-type":
            ok = ctx.tcount.get(key, 1) == 1
        elif name == "empty":
            ok = len(_element_children(element)) == 0 and not (element.text or "") and not any(
                child.tail for child in element)
        elif name == "root":
            ok = element is ctx.root
        elif name == "nth-child":
            ok = _nth_matches(argument, ctx.index.get(key, 1))
        elif name == "nth-last-child":
            ok = _nth_matches(argument, ctx.count.get(key, 1) - ctx.index.get(key, 1) + 1)
        elif name == "nth-of-type":
            ok = _nth_matches(argument, ctx.tindex.get(key, 1))
        elif name == "nth-last-of-type":
            ok = _nth_matches(argument, ctx.tcount.get(key, 1) - ctx.tindex.get(key, 1) + 1)
        elif name == "not":
            ok = not any(_match_compound(element, inner, ctx) for inner in argument)
        else:  # pragma: no cover - rejected at parse time
            raise UnsupportedSelector(f"pseudo-class :{name} is not supported")
        if not ok:
            return False
    return True


def _match_chain(element, chain, position, ctx):
    combinator, compound = chain[position]
    if not _match_compound(element, compound, ctx):
        return False
    if position == 0:
        return True
    previous = position - 1
    if combinator == ">":
        parent = ctx.parent.get(id(element))
        return parent is not None and _match_chain(parent, chain, previous, ctx)
    if combinator == " ":
        parent = ctx.parent.get(id(element))
        while parent is not None:
            if _match_chain(parent, chain, previous, ctx):
                return True
            parent = ctx.parent.get(id(parent))
        return False
    siblings = ctx.siblings(element)
    here = ctx.index.get(id(element), 1) - 1
    if combinator == "+":
        return here > 0 and _match_chain(siblings[here - 1], chain, previous, ctx)
    return any(_match_chain(siblings[j], chain, previous, ctx) for j in range(here))  # "~"


def parse_css(selector):
    """Parse a selector list; raises ``UnsupportedSelector`` outside the subset."""
    if not isinstance(selector, str) or not selector.strip():
        raise UnsupportedSelector("CSS selector is empty")
    return _CssParser(selector).parse_list()


def css_select(root, selector):
    """Elements of *root*'s subtree matching *selector*, in document order, without duplicates."""
    chains = parse_css(selector)
    ctx = _Context(root)
    return [
        element for element in ctx.elements
        if any(_match_chain(element, chain, len(chain) - 1, ctx) for chain in chains)
    ]


# ---------------------------------------------------------------------------
# XPath
# ---------------------------------------------------------------------------

_XP_NAME = re.compile(r"[A-Za-z_][\w.-]*")
_XP_ATTR = re.compile(r"[A-Za-z_][\w.-]*")
_XP_STRING = r"""(?:'([^']*)'|"([^"]*)")"""
_XP_PRED_ATTR_EXISTS = re.compile(r"^@(" + _XP_ATTR.pattern + r")$")
_XP_PRED_ATTR_CMP = re.compile(r"^@(" + _XP_ATTR.pattern + r")\s*(!?=)\s*" + _XP_STRING + r"$")
_XP_PRED_FUNC = re.compile(
    r"^(contains|starts-with)\(\s*@(" + _XP_ATTR.pattern + r")\s*,\s*" + _XP_STRING + r"\s*\)$")


class _Step:
    __slots__ = ("descendant", "name", "predicates")

    def __init__(self, descendant, name, predicates):
        self.descendant = descendant
        self.name = name
        self.predicates = predicates


def _xp_fail(path, message):
    raise UnsupportedSelector(f"{message} in XPath {path!r} (zero-dependency fallback supports "
                              "only simple /, // name-test paths with basic predicates)")


def _read_predicate(path, i):
    """Return (predicate_text, next_index) for the '[' at path[i]."""
    depth = 0
    j = i
    while j < len(path):
        char = path[j]
        if char in "'\"":
            end = path.find(char, j + 1)
            if end < 0:
                _xp_fail(path, "unterminated string")
            j = end
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return path[i + 1:j].strip(), j + 1
        j += 1
    _xp_fail(path, "unbalanced '['")


def _compile_predicate(path, text):
    if re.fullmatch(r"\d+", text):
        position = int(text)
        if position < 1:
            _xp_fail(path, "positions start at 1")
        return ("pos", position)
    if text == "last()":
        return ("last", None)
    match = _XP_PRED_ATTR_EXISTS.match(text)
    if match:
        return ("attr", match.group(1))
    match = _XP_PRED_ATTR_CMP.match(text)
    if match:
        value = match.group(3) if match.group(3) is not None else match.group(4)
        return ("eq" if match.group(2) == "=" else "ne", (match.group(1), value))
    match = _XP_PRED_FUNC.match(text)
    if match:
        value = match.group(3) if match.group(3) is not None else match.group(4)
        return (match.group(1), (match.group(2), value))
    _xp_fail(path, f"unsupported predicate [{text}]")


def parse_xpath(path):
    """Return ``(relative, steps, terminal)``; raises ``UnsupportedSelector`` outside the subset.

    *terminal* is ``None``, ``("text", descendant)`` or ``("attr", name, descendant)``.
    """
    if not isinstance(path, str) or not path.strip():
        raise UnsupportedSelector("XPath is empty")
    text = path.strip()
    relative = False
    i = 0
    if text.startswith("./"):
        relative = True
        i = 1
    elif text.startswith("/"):
        pass
    else:
        _xp_fail(path, "path must start with '/', '//', './' or './/'")
    steps = []
    terminal = None
    while i < len(text):
        if not text.startswith("/", i):
            _xp_fail(path, f"unexpected {text[i]!r} at position {i}")
        descendant = text.startswith("//", i)
        i += 2 if descendant else 1
        if text.startswith("text()", i):
            i += 6
            terminal = ("text", descendant)
        elif text.startswith("@", i):
            match = _XP_ATTR.match(text, i + 1)
            if not match:
                _xp_fail(path, "invalid attribute name")
            i = match.end()
            terminal = ("attr", match.group(0), descendant)
        elif text.startswith("*", i):
            i += 1
            name = "*"
        else:
            match = _XP_NAME.match(text, i)
            if not match:
                _xp_fail(path, f"unsupported step at position {i}")
            name = match.group(0).lower()
            i = match.end()
            if text.startswith(":", i):
                _xp_fail(path, "namespace prefixes and axes are not supported")
        if terminal is not None:
            if i != len(text):
                _xp_fail(path, "text() and @attr must be the last step")
            break
        predicates = []
        while text.startswith("[", i):
            body, i = _read_predicate(text, i)
            predicates.append(_compile_predicate(path, body))
        if text.startswith("(", i):
            _xp_fail(path, "function calls are not supported")
        steps.append(_Step(descendant, name, predicates))
    if not steps and terminal is None:
        _xp_fail(path, "no location steps")
    return relative, steps, terminal


class _Document:
    """Virtual document node: its only child is the root element."""


_DOCUMENT = _Document()


def _children(node, root):
    return [root] if node is _DOCUMENT else _element_children(node)


def _descendants_or_self(node, root):
    if node is _DOCUMENT:
        yield node
        yield from (e for e in root.iter() if _is_el(e))
        return
    yield from (e for e in node.iter() if _is_el(e))


def _apply_predicates(candidates, predicates):
    for kind, argument in predicates:
        if kind == "pos":
            candidates = candidates[argument - 1:argument]
        elif kind == "last":
            candidates = candidates[-1:]
        elif kind == "attr":
            candidates = [e for e in candidates if argument in e.attrib]
        elif kind == "eq":
            candidates = [e for e in candidates if e.attrib.get(argument[0]) == argument[1]]
        elif kind == "ne":
            # XPath '!=' is false when the attribute is absent
            candidates = [e for e in candidates
                          if argument[0] in e.attrib and e.attrib[argument[0]] != argument[1]]
        elif kind == "contains":
            candidates = [e for e in candidates if argument[1] in e.attrib.get(argument[0], "")]
        else:  # starts-with
            candidates = [e for e in candidates if e.attrib.get(argument[0], "").startswith(argument[1])]
    return candidates


def xpath_select(root, path):
    """Elements selected by *path*, in document order, without duplicates."""
    relative, steps, terminal = parse_xpath(path)
    if terminal is not None:
        raise UnsupportedSelector(
            f"XPath {path!r} selects text or attribute values, not elements")
    context = [root] if relative else [_DOCUMENT]
    for step in steps:
        selected = []
        seen = set()
        for node in context:
            parents = _descendants_or_self(node, root) if step.descendant else (node,)
            for parent in parents:
                candidates = [
                    child for child in _children(parent, root)
                    if step.name == "*" or child.tag.lower() == step.name
                ]
                for element in _apply_predicates(candidates, step.predicates):
                    if id(element) not in seen:
                        seen.add(id(element))
                        selected.append(element)
        context = selected
    order = {id(element): index for index, element in enumerate(root.iter())}
    return sorted(context, key=lambda element: order.get(id(element), 1 << 60))
