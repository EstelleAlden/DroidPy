"""Tests for Frostwork's strict zero-dependency fallback backend.

Every test runs with html5lib / cssselect2 / elementpath blocked, so it exercises
the fallback even on machines that have the real libraries installed. Where
soupsieve (CSS) or lxml (XPath) are available, results are compared against them
as an independent reference.
"""
from __future__ import annotations

import importlib.abc
import sys
import unittest
from contextlib import contextmanager
from xml.etree import ElementTree as ET

from frostwork import UnsupportedSelector, engine
from frostwork import _fallback

_BLOCKED = ("html5lib", "cssselect2", "elementpath")


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _BLOCKED:
            raise ImportError(f"{name} blocked for fallback test")
        return None


@contextmanager
def fallback_only():
    saved = {name: module for name, module in sys.modules.items()
             if name.split(".")[0] in _BLOCKED}
    for name in saved:
        del sys.modules[name]
    blocker = _Blocker()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


def tags(elements):
    return [element.tag for element in elements]


def ids(elements):
    return [element.get("id") or element.text for element in elements]


def dump(element):
    return ET.tostring(element, encoding="unicode", method="html")


class FallbackTestCase(unittest.TestCase):
    def setUp(self):
        manager = fallback_only()
        manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)


class BackendReportTests(FallbackTestCase):
    def test_backends_report_fallback(self):
        self.assertEqual(engine.backends(),
                         {"html": "fallback", "css": "fallback", "xpath": "fallback"})


class ParserTests(FallbackTestCase):
    def parse(self, source):
        return engine.parse_document(source)

    def test_single_html_head_body(self):
        root = self.parse("<!doctype html><html><head><title>T</title></head>"
                          "<body><p>x</p></body></html>")
        self.assertEqual(root.tag, "html")
        self.assertEqual(tags(root), ["head", "body"])
        self.assertEqual(len([e for e in root.iter("html")]), 1)

    def test_fragment_gets_html_and_body(self):
        root = self.parse("<p>a</p><p>b</p>")
        self.assertEqual(root.tag, "html")
        self.assertEqual(tags(root), ["body"])
        self.assertEqual(tags(root.find("body")), ["p", "p"])

    def test_head_elements_go_to_head(self):
        root = self.parse("<title>T</title><meta charset=utf-8><p>x</p>")
        self.assertEqual(tags(root), ["head", "body"])
        self.assertEqual(tags(root.find("head")), ["title", "meta"])

    def test_implied_li_end_tags(self):
        root = self.parse("<ul><li>1<li>2<li>3</ul>")
        ul = root.find(".//ul")
        self.assertEqual(tags(ul), ["li", "li", "li"])
        self.assertEqual([li.text for li in ul], ["1", "2", "3"])

    def test_nested_lists_keep_inner_li(self):
        root = self.parse("<ul><li>a<ul><li>b<li>c</ul><li>d</ul>")
        outer = root.find(".//ul")
        self.assertEqual(len(outer.findall("li")), 2)
        self.assertEqual(len(outer.find("li").find("ul").findall("li")), 2)

    def test_implied_p_end_tags(self):
        root = self.parse("<p>a<p>b<div>c</div><p>d")
        self.assertEqual(tags(root.find("body")), ["p", "p", "div", "p"])

    def test_definition_list_and_options(self):
        root = self.parse("<dl><dt>a<dd>b<dt>c<dd>d</dl><select><option>1<option>2</select>")
        self.assertEqual(tags(root.find(".//dl")), ["dt", "dd", "dt", "dd"])
        self.assertEqual(tags(root.find(".//select")), ["option", "option"])

    def test_table_implied_tbody_tr_and_cells(self):
        root = self.parse("<table><tr><td>a<td>b<tr><td>c</table>")
        table = root.find(".//table")
        self.assertEqual(tags(table), ["tbody"])
        rows = table.find("tbody").findall("tr")
        self.assertEqual(len(rows), 2)
        self.assertEqual([cell.text for cell in rows[0]], ["a", "b"])

    def test_nested_table_does_not_close_outer_cell(self):
        root = self.parse("<table><tr><td>x<table><tr><td>y</table>z<td>w</table>")
        outer = root.find(".//table")
        cells = outer.find("tbody").find("tr").findall("td")
        self.assertEqual(len(cells), 2)
        self.assertIsNotNone(cells[0].find(".//table"))

    def test_void_elements(self):
        root = self.parse("<p>a<br>b<img src=x><input name=q><source src=s><wbr>c</p>")
        paragraph = root.find(".//p")
        self.assertEqual(tags(paragraph), ["br", "img", "input", "source", "wbr"])
        self.assertEqual(paragraph.text, "a")
        self.assertEqual(paragraph.find("br").tail, "b")
        self.assertEqual(paragraph.find("wbr").tail, "c")

    def test_valueless_and_duplicate_attributes(self):
        root = self.parse('<input disabled name=a name=b><a href="/x" href="/y">l</a>')
        field = root.find(".//input")
        self.assertEqual(field.attrib, {"disabled": "", "name": "a"})
        self.assertEqual(root.find(".//a").get("href"), "/x")
        dump(root)  # must be serialisable (no None attribute values)

    def test_self_closing_non_void_stays_open_like_html(self):
        root = self.parse("<div/><p>in</p>")
        self.assertEqual(tags(root.find(".//div")), ["p"])

    def test_stray_end_tags_are_ignored(self):
        root = self.parse("<div><p>a</span></p></b>b</div>c")
        self.assertEqual(root.find(".//p").text, "a")
        self.assertEqual(root.find(".//div").find("p").tail, "b")

    def test_end_tag_cannot_escape_table_cell(self):
        root = self.parse("<div><table><tr><td>a</div>b</table></div>")
        # </div> inside the cell is ignored, so "b" stays in the cell (as in HTML5)
        self.assertEqual(root.find(".//td").text, "ab")

    def test_content_after_body_close_is_kept(self):
        root = self.parse("<html><body><p>a</p></body></html><p>late</p>")
        self.assertEqual([p.text for p in root.findall(".//p")], ["a", "late"])
        self.assertEqual(len(root.findall("body")), 1)

    def test_entities_comments_script(self):
        root = self.parse("<p>a &amp; b &lt; c<!-- hidden --></p>"
                          "<script>if (a<b && c>d) { x = '</p>'; }</script>")
        self.assertEqual(root.find(".//p").text, "a & b < c")
        self.assertEqual(root.find(".//script").text, "if (a<b && c>d) { x = '</p>'; }")

    def test_pre_drops_first_newline(self):
        root = self.parse("<pre>\nline1\nline2</pre>")
        self.assertEqual(root.find(".//pre").text, "line1\nline2")

    def test_headings_do_not_nest(self):
        root = self.parse("<h1>a<h2>b</h2>")
        self.assertEqual(tags(root.find("body")), ["h1", "h2"])

    def test_empty_and_whitespace_documents(self):
        for source in ("", "   ", "\n"):
            root = self.parse(source)
            self.assertEqual(root.tag, "html")

    def test_text_between_elements_is_tail(self):
        root = self.parse("<div><b>x</b> and <i>y</i> end</div>")
        div = root.find(".//div")
        self.assertEqual(div.find("b").tail, " and ")
        self.assertEqual(div.find("i").tail, " end")


HTML = (
    '<html><head><title>T</title></head><body>'
    '<div id="a" class="box wide"><p id="p1">Hello <b id="b1">w</b>!</p>'
    '<p id="p2" class="z">two</p><span id="s1" data-k="v-1">s</span></div>'
    '<ul id="u"><li id="l1" class="x">1</li><li id="l2">2</li><li id="l3" class="x">3</li>'
    '<li id="l4">4</li></ul>'
    '<a id="link" href="/u?a=1,2" title="Go Home">link</a>'
    '<div id="e"></div><div id="n"><div id="n2"><p id="p3">deep</p></div></div>'
    '</body></html>'
)

CSS_CASES = [
    "p", "div p", "div > p", "div > p.z", "li", "p, b", "b, p", "li.x", "li:not(.x)",
    "#a .z", "#a > .z", ".box.wide", ".box .wide", "a[href]", 'a[href*="u?a"]',
    'a[href="/u?a=1,2"]', 'a[href^="/u"]', 'a[href$="1,2"]', 'a[title~="Home"]',
    'span[data-k|="v"]', "li:first-child", "li:last-child", "li:nth-child(2)",
    "li:nth-child(odd)", "li:nth-child(even)", "li:nth-child(2n+1)", "li:nth-child(-n+2)",
    "li:nth-last-child(1)", "li:nth-of-type(3)", "li:first-of-type", "li:last-of-type",
    "ul li + li", "ul li ~ li", "li.x + li", "li.x ~ li", "p:only-child", "div:empty",
    "html", ":root", "body > div", "div div p", "div > div > p", "*", "div *",
    "p:first-child", "p:last-child", "p:nth-of-type(2)", "p:not(.z)", "li:not(.x):not(#l2)",
    "a[href='/u?a=1,2' i]", 'a[HREF]', "DIV#a", "UL LI",
]


def _soup_available():
    try:
        import bs4  # noqa: F401
        import soupsieve  # noqa: F401
    except ImportError:
        return False
    return True


def _lxml_available():
    try:
        import lxml.html  # noqa: F401
    except ImportError:
        return False
    return True


class CssTests(FallbackTestCase):
    def setUp(self):
        super().setUp()
        self.root = engine.parse_document(HTML)

    def select(self, selector):
        return engine._css_elements(self.root, selector)

    def test_basic_results(self):
        self.assertEqual(ids(self.select("div > p.z")), ["p2"])
        self.assertEqual(ids(self.select("li.x")), ["l1", "l3"])
        self.assertEqual(ids(self.select("li:not(.x)")), ["l2", "l4"])
        self.assertEqual(ids(self.select("p, b")), ["p1", "b1", "p2", "p3"])  # document order
        self.assertEqual(ids(self.select("ul li + li")), ["l2", "l3", "l4"])
        self.assertEqual(ids(self.select("li:nth-child(2n+1)")), ["l1", "l3"])
        self.assertEqual(ids(self.select("li:nth-child(-n+2)")), ["l1", "l2"])

    def test_no_duplicates_when_several_selectors_match(self):
        self.assertEqual(ids(self.select("li, li.x, #l1")), ["l1", "l2", "l3", "l4"])

    def test_commas_inside_attribute_values(self):
        self.assertEqual(ids(self.select('a[href="/u?a=1,2"]')), ["link"])
        self.assertEqual(ids(self.select('a[href="/u?a=1,2"], b')), ["b1", "link"])

    def test_values_through_engine_api(self):
        self.assertEqual(engine.select_values(self.root, "a::attr(href)"), ["/u?a=1,2"])
        self.assertEqual(engine.select_values(self.root, "p::text"), ["Hello ", "!", "two", "deep"])
        self.assertEqual(engine.select_values(self.root, "#p1::text"), ["Hello ", "!"])
        self.assertEqual(engine.select_values(self.root, "#p1 ::text"), ["Hello ", "w", "!"])

    def test_unsupported_syntax_raises_instead_of_guessing(self):
        bad = [
            "p:has(b)", "a:contains(link)", "p::before", "p[", "p[href", "p,", ",p", "> p", "p >",
            "p > > b", "p:nth-child()", "p:nth-child(foo)", "li:nth-child", "p:unknown",
            "div:not()", "div:not(p b)", "div:not(p > b)", r"a\:b", "p:first-child(2)", "",
            "   ", "p!", "p{}", "[=x]", "a[href=]", 'a[href="x]',
        ]
        for selector in bad:
            with self.subTest(selector=selector):
                with self.assertRaises(UnsupportedSelector):
                    engine._css_elements(self.root, selector)

    def test_validate_selector_rejects_bad_css(self):
        for selector in ("p:has(b)", "p[", "p::before"):
            with self.subTest(selector=selector):
                with self.assertRaises(UnsupportedSelector):
                    engine.validate_selector(selector, "css")
        self.assertEqual(engine.validate_selector("li.x", "css"), ("li.x", "css"))

    def test_select_nodes_css(self):
        self.assertEqual(ids(engine.select_nodes(self.root, "ul > li.x")), ["l1", "l3"])
        with self.assertRaises(UnsupportedSelector):
            engine.select_nodes(self.root, "li::text")

    @unittest.skipUnless(_soup_available(), "bs4/soupsieve not installed")
    def test_matches_soupsieve_reference(self):
        import bs4
        soup = bs4.BeautifulSoup(HTML, "html.parser")
        for selector in CSS_CASES:
            with self.subTest(selector=selector):
                expected = [(node.name, node.get("id")) for node in soup.select(selector)]
                actual = [(node.tag, node.get("id")) for node in self.select(selector)]
                self.assertEqual(actual, expected)


XPATH_CASES = [
    "//p", "//div/p", "//div//b", "/html/body/div", "//div[@id='a']/p", '//div[@id="a"]/p',
    "//li[2]", "//li[last()]", "//ul/li[1]", "//li[@class='x']", "//li[@class]",
    "//li[@class!='x']", "//a[contains(@href,'u?a')]", "//a[starts-with(@href,'/u')]",
    "//*[@id='p2']", "//div[@id='n']//p", "//div/div/p", "//body/*", "//p[1]", "//p[2]",
    "//ul/li[2][@id='l2']", "//ul/li[@class='x'][2]", "//li[@id='l1']", "/html/head/title",
    "//span[@data-k='v-1']", "//DIV[@id='a']",
]


class XPathTests(FallbackTestCase):
    def setUp(self):
        super().setUp()
        self.root = engine.parse_document(HTML)

    def test_basic_results(self):
        self.assertEqual(ids(engine.select_nodes(self.root, "//div[@id='a']/p")), ["p1", "p2"])
        self.assertEqual(ids(engine.select_nodes(self.root, "//li[2]")), ["l2"])
        self.assertEqual(ids(engine.select_nodes(self.root, "//li[last()]")), ["l4"])
        self.assertEqual(ids(engine.select_nodes(self.root, "//div//b")), ["b1"])
        self.assertEqual(ids(engine.select_nodes(self.root, "//div/div/p")), ["p3"])

    def test_values_text_and_attributes(self):
        self.assertEqual(engine.select_values(self.root, "//p[@id='p1']/text()"), ["Hello ", "!"])
        self.assertEqual(engine.select_values(self.root, "//a/@href"), ["/u?a=1,2"])
        self.assertEqual(engine.select_values(self.root, "//li/@id"), ["l1", "l2", "l3", "l4"])

    def test_relative_path_from_a_container(self):
        container = engine.select_nodes(self.root, "//ul")[0]
        self.assertEqual(ids(engine.select_nodes(container, ".//li[@class='x']")), ["l1", "l3"])
        self.assertEqual(ids(engine.select_nodes(container, "./li")), ["l1", "l2", "l3", "l4"])

    def test_unsupported_xpath_raises_instead_of_returning_empty(self):
        bad = [
            "//p[", "//p[[[", "//div/following-sibling::p", "//p[position()>1]", "//p[text()='x']",
            "//p[@a and @b]", "//p | //b", "count(//p)", "//p/..", "//ns:p", "//p[0]",
            "normalize-space(//p)", "///p", "//", "/", "//p/text()/b", "//p[@a=]",
            "//p[contains(.,'x')]", "../p", "//p[@a='x]",
        ]
        for path in bad:
            with self.subTest(path=path):
                with self.assertRaises(UnsupportedSelector):
                    engine.select_nodes(self.root, path, "xpath")

    def test_validate_selector_rejects_bad_xpath(self):
        for path in ("//p[[[", "//p[", "//div/following-sibling::p"):
            with self.subTest(path=path):
                with self.assertRaises(UnsupportedSelector):
                    engine.validate_selector(path, "xpath")
        self.assertEqual(engine.validate_selector("//li[2]", "xpath"), ("//li[2]", "xpath"))
        self.assertEqual(engine.validate_selector("//a/@href", "xpath"), ("//a/@href", "xpath"))
        self.assertEqual(engine.validate_selector("//p/text()", "xpath"), ("//p/text()", "xpath"))

    def test_extract_columns_non_strict_returns_empty_column_for_unsupported(self):
        columns = engine.extract_columns(self.root, ["li", "li:has(b)"], strict=False)
        self.assertEqual(len(columns[0]), 4)
        self.assertEqual(columns[1], [])
        with self.assertRaises(UnsupportedSelector):
            engine.extract_columns(self.root, ["li", "li:has(b)"], strict=True)

    @unittest.skipUnless(_lxml_available(), "lxml not installed")
    def test_matches_lxml_reference(self):
        import lxml.html
        reference = lxml.html.fromstring(HTML)
        for path in XPATH_CASES:
            with self.subTest(path=path):
                expected = [(node.tag, node.get("id")) for node in reference.xpath(path)]
                # lxml matches tag names case-sensitively; HTML names are lower-case
                actual = [(node.tag, node.get("id")) for node in engine.select_nodes(self.root, path, "xpath")]
                if "DIV" in path:
                    expected = [(node.tag, node.get("id")) for node in reference.xpath(path.replace("DIV", "div"))]
                self.assertEqual(actual, expected)


class DifferentialParserTests(FallbackTestCase):
    @unittest.skipUnless(_lxml_available(), "lxml not installed")
    def test_structure_matches_lxml_on_messy_but_common_html(self):
        import lxml.html
        samples = [
            "<ul><li>1<li>2<li>3</ul>",
            "<p>a<p>b<div>c</div><p>d",
            "<table><tr><td>a<td>b<tr><td>c</table>",
            "<dl><dt>a<dd>b<dt>c<dd>d</dl>",
            "<select><option>1<option>2</select>",
            "<div><b>x</b> and <i>y</i> end<br>tail<img src=a></div>",
        ]

        def shape(element):
            return (element.tag, [shape(child) for child in element if isinstance(child.tag, str)],
                    (element.text or "").strip())

        for sample in samples:
            with self.subTest(sample=sample):
                ours = engine.parse_document(sample)
                theirs = lxml.html.document_fromstring(sample)
                ours_body = ours.find("body")
                theirs_body = theirs.find("body")

                def strip_tbody(node):
                    # libxml2 does not add <tbody>; HTML5 does. Compare without it.
                    flat = []
                    for child in node:
                        if not isinstance(child.tag, str):
                            continue
                        if child.tag == "tbody":
                            flat.extend(strip_tbody(child))
                        else:
                            flat.append((child.tag, strip_tbody(child), (child.text or "").strip()))
                    return flat

                self.assertEqual(strip_tbody(ours_body), strip_tbody(theirs_body))


if __name__ == "__main__":
    unittest.main()
