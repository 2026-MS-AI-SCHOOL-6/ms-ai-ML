/* Swagger(/docs) 보조: /v1/transform·/v1/transform/retry에서 고른 스타일에 있는 기장만, 고른 스타일·기장에 있는 컬만 드롭다운에 보이게 한다.
   조합표 window.VI_SHAPES = [[style, length, curl], ...] (data/prompts.json의 shapes = BE DB의 HairStyleLengthCurl, 값은 modelTag)는
   /docs 페이지가 넣어 준다 (app/main.py).
   기본 Swagger UI는 칸끼리 이어진 목록을 지원하지 않아서, 그려진 화면에서 맞지 않는 항목을 숨기고
   지금 값이 맞지 않으면 첫 항목으로 바꾼다. 바꿀 때 change 이벤트를 보내서 Swagger(React)가 보낼 값도 같이 바뀐다.
   Swagger UI 5: 요청 본문의 칸 한 줄이 tr[data-property-name="칸 이름"]이다. */
(() => {
  const SHAPES = window.VI_SHAPES || [];
  const PATHS = ["/v1/transform", "/v1/transform/retry"]; // 스타일·기장·컬 칸이 있는 경로
  const norm = (v) => String(v || "").trim().replace(/\s+/g, " ").toLowerCase();
  const lengthsFor = (style) => new Set(SHAPES.filter((s) => norm(s[0]) === norm(style)).map((s) => s[1]));
  const curlsFor = (style, length) =>
    new Set(SHAPES.filter((s) => norm(s[0]) === norm(style) && norm(s[1]) === norm(length)).map((s) => s[2]));
  const setValue = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set;

  const opblock = (path) =>
    [...document.querySelectorAll(".opblock")].find(
      (o) => (o.querySelector(".opblock-summary-path")?.textContent || "").replace(/\u200b/g, "") === path,
    );
  const field = (op, name) => op.querySelector(`tr[data-property-name="${name}"] select`);

  // allowed에 없는 항목은 숨기고 고를 수 없게 한다. 지금 값이 없으면 남은 첫 항목으로 바꾼다
  function restrict(select, allowed) {
    for (const opt of select.options) {
      if (!opt.value) continue; // 빈 값(--) 자리
      const hide = !allowed.has(opt.value);
      if (opt.hidden !== hide) {
        opt.hidden = hide;
        opt.disabled = hide;
      }
    }
    if (allowed.size && !allowed.has(select.value)) {
      const first = [...select.options].find((o) => o.value && allowed.has(o.value));
      if (first) {
        setValue.call(select, first.value);
        select.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
  }

  function apply() {
    for (const path of PATHS) {
      const op = opblock(path);
      if (!op) continue;
      const style = field(op, "style");
      const length = field(op, "length");
      const curl = field(op, "curl");
      if (!style || !length || !curl) continue; // Try it out 전에는 드롭다운이 없다
      restrict(length, lengthsFor(style.value));
      restrict(curl, curlsFor(style.value, length.value));
    }
  }

  let queued = false;
  const schedule = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      apply();
    });
  };
  document.addEventListener("change", (e) => e.target instanceof HTMLSelectElement && schedule(), true);
  new MutationObserver(schedule).observe(document.documentElement, { childList: true, subtree: true });
})();
