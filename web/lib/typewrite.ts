// Vanilla JS typewriter — mutates the DOM directly.
// Use this in components where React re-renders would conflict with
// imperatively managed styles (e.g. canvas-animated opacity on the same node).

export function typewrite(
  el: HTMLElement,
  text: string,
  speed: number,
  onDone?: () => void
): () => void {
  const cursor = document.createElement("span");
  cursor.className = "tw-cursor";
  cursor.setAttribute("aria-hidden", "true");
  cursor.textContent = "|";
  el.appendChild(cursor);

  let i = 0;
  let tid: ReturnType<typeof setTimeout>;
  const id = setInterval(() => {
    i++;
    cursor.insertAdjacentText("beforebegin", text[i - 1]);
    if (i >= text.length) {
      clearInterval(id);
      tid = setTimeout(() => cursor.remove(), 800);
      onDone?.();
    }
  }, speed);

  return () => {
    clearInterval(id);
    clearTimeout(tid);
  };
}
