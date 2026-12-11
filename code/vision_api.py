"""Transcribe a formula with an OpenAI-compatible vision endpoint."""

from base64 import b64encode
from dataclasses import dataclass, field
import json
from os import getenv
import re
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


PROMPT = (
    "Transcribe the mathematical formula in this image exactly as written. "
    "Preserve the symbols, case, indices, limits and layout without solving or correcting it. "
    "Return only the body of a single LaTeX display formula, using standard amsmath and amssymb. "
    "Use aligned, gathered or matrix environments for rows. Do not include math delimiters, "
    "a document preamble, comments or Markdown. If it cannot be read, reply UNREADABLE."
)
REQUEST_TIMEOUT = 60
MAX_RESPONSE_BYTES = 256 * 1024
MAX_LATEX_CHARS = 6000
QWEN_MODEL = "qwen4-max"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_KEYCHAIN_SERVICE = "MI2LaTeX DashScope"

# The PNG renderer runs pdfLaTeX. External output may only use these math
# commands and environments, including inside arguments to other commands.
MATH_COMMANDS = frozenset(r"""
    frac dfrac tfrac binom dbinom tbinom cfrac sqrt overset underset stackrel
    left right middle big Big bigg Bigg bigl bigr bigm Bigl Bigr Bigm biggl biggr biggm Biggl Biggr Biggm
    displaystyle textstyle scriptstyle scriptscriptstyle limits nolimits substack sideset
    mathrm mathit mathbf mathsf mathtt mathcal mathbb mathfrak mathnormal boldsymbol bm
    text textrm textit textbf textsf texttt operatorname mathop mathbin mathrel mathord mathopen mathclose
    mathpunct mathinner overline underline overbrace underbrace overrightarrow overleftarrow
    overleftrightarrow underrightarrow underleftarrow underleftrightarrow cancel boxed phantom hphantom vphantom
    hat widehat bar vec dot ddot dddot ddddot tilde widetilde acute grave breve check mathring
    alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu
    nu xi omicron pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega
    Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
    sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth log ln lg exp lim limsup liminf
    max min sup inf arg det dim gcd hom ker deg Pr mod bmod pmod pod
    int iint iiint iiiint oint idotsint sum prod coprod bigcup bigcap bigsqcup bigvee bigwedge
    bigoplus bigotimes bigodot biguplus partial nabla infty ell imath jmath Re Im hbar hslash wp emptyset
    varnothing aleph beth complement forall exists nexists neg lnot land lor top bot angle measuredangle
    sphericalangle triangle prime backprime degree ast star circ bullet cdot times div pm mp dagger ddagger
    cap cup sqcap sqcup uplus vee wedge setminus smallsetminus wr amalg oplus otimes odot ominus oslash
    le leq ge geq neq ne approx approxgeq approxleq sim simeq cong equiv propto asymp doteq
    ll gg lesssim gtrsim lessapprox gtrapprox leqslant geqslant lessgtr gtrless prec succ preceq succeq
    subset supset subseteq supseteq subsetneq supsetneq sqsubset sqsupset sqsubseteq sqsupseteq
    in notin ni owns mid nmid parallel nparallel perp models vdash dashv Vdash vDash not
    to gets mapsto longmapsto leftarrow rightarrow leftrightarrow Leftarrow Rightarrow Leftrightarrow
    longleftarrow longrightarrow longleftrightarrow Longleftarrow Longrightarrow Longleftrightarrow
    implies impliedby iff uparrow downarrow updownarrow Uparrow Downarrow Updownarrow nearrow searrow
    swarrow nwarrow hookrightarrow hookleftarrow rightleftharpoons leftrightharpoons xrightarrow xleftarrow
    lbrace rbrace langle rangle lvert rvert lVert rVert vert Vert lfloor rfloor lceil rceil backslash
    dots ldots cdots vdots ddots dotsc dotsb dotsm dotsi dotso quad qquad enspace thinspace medspace thickspace
    colon space displaybreak pmb
""".split())
MATH_ENVIRONMENTS = frozenset("matrix pmatrix bmatrix Bmatrix vmatrix Vmatrix smallmatrix cases aligned alignedat gathered split array".split())
CONTROL_SEQUENCE = re.compile(r"\\([A-Za-z]+|[^A-Za-z])")
ENVIRONMENT_NAME = re.compile(r"\s*\{([A-Za-z]+)\}")
DISALLOWED_LITERAL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|\^\^|\\$")


class VisionError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep credentials and images at the configured endpoint.
        return None


def keychain_api_key():
    if sys.platform != "darwin":
        return ""
    try:
        item = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-a", QWEN_MODEL,
             "-s", QWEN_KEYCHAIN_SERVICE, "-w"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return item.stdout.strip() if item.returncode == 0 else ""


def api_status_error(status):
    if status in {401, 403}:
        return VisionError("大模型 API 鉴权失败，请检查密钥及模型权限。")
    if status in {400, 404, 422}:
        return VisionError("大模型 API 拒绝了图像请求，请检查地址和所选模型是否支持图片输入。")
    if status == 429:
        return VisionError("大模型 API 请求受限，请检查额度或稍后重试。")
    return VisionError("大模型服务暂不可用，请稍后重试。")


def normalize_latex(content):
    latex = content.replace("\r\n", "\n").strip()
    fenced = re.fullmatch(r"```(?:latex|tex|math)?[ \t]*\n(.*?)\n?```", latex, re.IGNORECASE | re.DOTALL)
    if fenced:
        latex = fenced[1].strip()
    for start, end in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
        if latex.startswith(start) and latex.endswith(end) and len(latex) >= len(start) + len(end):
            latex = latex[len(start):-len(end)].strip()
            break
    if not latex or latex.upper() == "UNREADABLE":
        raise VisionError("大模型未读出公式，请尝试截取更清晰的图片。")
    if len(latex) > MAX_LATEX_CHARS or DISALLOWED_LITERAL.search(latex):
        raise VisionError("大模型返回的内容无法安全渲染为公式。")

    for match in CONTROL_SEQUENCE.finditer(latex):
        command = match[1]
        if command in {"begin", "end"}:
            environment = ENVIRONMENT_NAME.match(latex, match.end())
            if environment and environment[1] in MATH_ENVIRONMENTS:
                continue
        elif command in MATH_COMMANDS or command in r"\{}%$_#&,;:!| />":
            continue
        raise VisionError("大模型返回了公式预览不支持的 LaTeX 命令。")

    literal = CONTROL_SEQUENCE.sub("", latex)
    if any(char in literal for char in "%$`"):
        raise VisionError("大模型返回了公式正文之外的内容。")
    return latex


@dataclass(frozen=True)
class VisionClient:
    endpoint: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def from_environment(cls):
        key = getenv("MI2LATEX_VISION_API_KEY", "").strip()
        model = getenv("MI2LATEX_VISION_MODEL", "").strip()
        if not key and not model:
            key = keychain_api_key()
            return cls(QWEN_BASE_URL + "/chat/completions", QWEN_MODEL, key) if key else None
        default_base = QWEN_BASE_URL if model == QWEN_MODEL else "https://api.openai.com/v1"
        base = getenv("MI2LATEX_VISION_BASE_URL", default_base).strip().rstrip("/")
        if not key or not model:
            raise VisionError("请同时设置 MI2LATEX_VISION_API_KEY 和 MI2LATEX_VISION_MODEL。")
        try:
            url = urlsplit(base)
            loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
            if (not url.hostname or url.username is not None or url.password is not None
                    or url.query or url.fragment or url.path.endswith("/chat/completions")
                    or (url.scheme != "https" and not (url.scheme == "http" and loopback))):
                raise ValueError("invalid URL")
            _ = url.port
        except ValueError as exc:
            raise VisionError("MI2LATEX_VISION_BASE_URL 应填写 HTTPS API 基础地址，例如 https://api.openai.com/v1。") from exc
        return cls(base + "/chat/completions", model, key)

    def post_with_urllib(self, body):
        request = Request(self.endpoint, body.encode("utf-8"), headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        })
        try:
            with build_opener(NoRedirect()).open(request, timeout=REQUEST_TIMEOUT) as response:
                return response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            with exc:
                raise api_status_error(exc.code) from exc
        except TimeoutError as exc:
            raise VisionError("大模型响应超时，请重新识别。") from exc
        except (URLError, OSError) as exc:
            raise VisionError("无法连接大模型 API，请检查服务地址和网络。") from exc

    def post_with_system_curl(self, body):
        # Use the native macOS TLS stack for DashScope. Keep the key and image
        # in stdin so they stay out of process arguments and temporary files.
        config = "\n".join((
            "header = " + json.dumps(f"Authorization: Bearer {self.api_key}"),
            "data-binary = " + json.dumps(body),
        ))
        try:
            response = subprocess.run(
                ["/usr/bin/curl", "--disable", "--silent", "--proto", "=https",
                 "--max-time", str(REQUEST_TIMEOUT), "--max-filesize", str(MAX_RESPONSE_BYTES),
                 "--write-out", "\n%{http_code}", "--header", "Content-Type: application/json",
                 "--config", "-", self.endpoint],
                input=config.encode("utf-8"), capture_output=True, timeout=REQUEST_TIMEOUT + 2,
            )
        except subprocess.TimeoutExpired as exc:
            raise VisionError("大模型响应超时，请重新识别。") from exc
        except OSError as exc:
            raise VisionError("无法连接大模型 API，请检查服务地址和网络。") from exc
        if response.returncode == 28:
            raise VisionError("大模型响应超时，请重新识别。")
        if response.returncode == 63:
            raise VisionError("大模型响应过长，请裁剪到单条公式后再试。")
        if response.returncode != 0:
            raise VisionError("无法连接大模型 API，请检查服务地址和网络。")
        raw, _, status = response.stdout.rpartition(b"\n")
        if status != b"200":
            raise api_status_error(int(status) if status.isdigit() else 0)
        return raw

    def transcribe(self, png):
        image_url = "data:image/png;base64," + b64encode(png).decode("ascii")
        body = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ],
        }
        dashscope = self.model == QWEN_MODEL and self.endpoint.startswith(QWEN_BASE_URL + "/")
        if dashscope:
            body.update(enable_thinking=False, max_completion_tokens=4096)
        post = self.post_with_system_curl if dashscope and sys.platform == "darwin" else self.post_with_urllib
        raw = post(json.dumps(body))
        if len(raw) > MAX_RESPONSE_BYTES:
            raise VisionError("大模型响应过长，请裁剪到单条公式后再试。")
        try:
            choice = json.loads(raw)["choices"][0]
            message = choice["message"]
            content = message["content"]
            if message.get("refusal") or not isinstance(content, str):
                raise VisionError("大模型未返回可用的 LaTeX。")
            if choice.get("finish_reason") == "length":
                raise VisionError("大模型返回的公式不完整，请裁剪到单条公式后再试。")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise VisionError("大模型 API 响应格式无效，请检查服务配置。") from exc
        return normalize_latex(content)
