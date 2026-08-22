import { useEffect, useRef, useState } from "react";

export function useTypewriter(
  text: string,
  speed: number,
  enabled: boolean,
  onDone?: () => void
): { displayed: string; cursorOn: boolean } {
  const [displayed, setDisplayed] = useState("");
  const [cursorOn, setCursorOn] = useState(false);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  useEffect(() => {
    if (!enabled) return;
    setDisplayed("");
    setCursorOn(true);
    let i = 0;
    let tid: ReturnType<typeof setTimeout>;
    const id = setInterval(() => {
      i++;
      setDisplayed(text.slice(0, i));
      if (i >= text.length) {
        clearInterval(id);
        tid = setTimeout(() => setCursorOn(false), 800);
        onDoneRef.current?.();
      }
    }, speed);
    return () => {
      clearInterval(id);
      clearTimeout(tid);
    };
  }, [enabled, text, speed]);

  return { displayed, cursorOn };
}
