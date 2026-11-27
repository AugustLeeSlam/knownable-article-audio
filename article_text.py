"""Extract spoken paragraphs from a visible, published English Knownable article."""
import hashlib
import re
from urllib.request import Request, urlopen

from lxml import html

HOST = "https://www.knownable.com/en/blog/"
IGNORED = {"figure", "figcaption", "aside", "nav", "form", "style", "script", "img", "del"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = {"p", "ul", "ol", "li", "blockquote", "table", "section", "div", *HEADINGS}


def compact(text):
    return " ".join(text.split())


def sentence(text):
    return text if re.search(r"""[.!?…:]["'”’)]*$""", text) else text + "."


def hidden(element):
    return (not isinstance(element.tag, str) or element.tag in IGNORED
            or element.get("aria-hidden") == "true")


def inner(element):
    if hidden(element):
        return ""
    if element.tag == "br":
        return " "
    return (element.text or "") + "".join(inner(child) + (child.tail or "") for child in element)


def clean(text):
    return compact(re.sub(r"\b(?:https?://|www\.)\S+", "", text, flags=re.I))


def ordinary(root):
    result = []

    def visit(el):
        if hidden(el):
            return
        tag = el.tag.lower()
        if tag == "table":
            rows = [[clean(inner(cell)) for cell in row.xpath("./th|./td")] for row in el.xpath(".//tr")]
            if rows:
                headers, *rows = rows
                for row in rows:
                    bits = [sentence(f"{headers[i]}: {value}" if i < len(headers) and headers[i] else value)
                            for i, value in enumerate(row) if value]
                    if bits:
                        result.append(" ".join(bits))
            return
        if tag in HEADINGS or tag == "p":
            if tag == "p" and len(el) == 1 and el[0].tag == "em" and not compact((el.text or "") + (el[0].tail or "")):
                previous = el.getprevious()
                if previous is not None and previous.tag == "p" and previous.xpath(".//img") and not clean(inner(previous)):
                    return
            value = clean(inner(el))
            if value:
                result.append(sentence(value) if tag in HEADINGS else value)
            return
        if tag == "li":
            leading = (el.text or "") + "".join(inner(child) + (child.tail or "") for child in el if child.tag not in BLOCKS)
            if clean(leading):
                result.append(clean(leading))
            for child in el:
                if child.tag in BLOCKS:
                    visit(child)
            return
        for child in el:
            visit(child)
    visit(root)
    return result


def profile(root):
    lines = []
    for element in root.iterdescendants("h2", "h3", "h4", "p", "li", "blockquote"):
        if "label-caps" in element.get("class", "").split() or element.xpath(".//p|.//li|.//blockquote"):
            continue
        if any(hidden(parent) for parent in [element, *element.iterancestors()]):
            continue
        value = compact(element.text_content())
        if value:
            lines.append(sentence(value) if element.tag in HEADINGS else value)
    return lines


def extract(markup, slug, kind):
    tree = html.fromstring(markup)
    canonicals = tree.xpath("//link[@rel='canonical']/@href")
    if canonicals != [HOST + slug]:
        raise ValueError(f"Unexpected canonical for {slug}: {canonicals}")
    if kind == "article":
        targets = tree.xpath("//*[@id='article-body']")
        fn = ordinary
    elif kind == "interview":
        targets = tree.xpath("//main//article")
        fn = profile
    else:
        raise ValueError("Unknown article kind")
    if len(targets) != 1:
        raise ValueError(f"Missing unique article narrative for {slug}")
    paragraphs = fn(targets[0])
    if not paragraphs:
        raise ValueError(f"Empty narrative for {slug}")
    return paragraphs


def fingerprint(lines):
    return hashlib.sha256("\n\n".join(lines).encode("utf8")).hexdigest()


def fetch_published(slug):
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError("Invalid article slug")
    url = HOST + slug
    req = Request(url, headers={"User-Agent": "Knownable audio publisher/1.0", "Accept": "text/html"})
    with urlopen(req, timeout=45) as response:
        if response.status != 200 or response.geturl() != url or response.headers.get_content_type() != "text/html":
            raise ValueError(f"Expected the public English article at {url}")
        data = response.read(4_000_001)
        if len(data) > 4_000_000:
            raise ValueError("Page exceeded the expected size")
        return data.decode("utf8")