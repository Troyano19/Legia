import { useCallback, useEffect, useRef, useState } from "react";
import {MAX_CHARS} from "../services/translator"


export function useTranslator(){
    const [text, setText] = useState("");
    const [translation, setTranslation] = useState("");
    const [direction, setDirection] = useState({source: "es", target: "leo"});
    const [status, setStatus] = useState("idle");
    const [attempt, setAttempt] = useState(0);
    const skipNextRequest = useRef(false);

    useEffect(() => {
        if(skipNextRequest.current){
            skipNextRequest.current = false;
            return undefined;
        }

        if(text.trim() === ""){
            setTranslation("");
            setStatus("idle");
            return undefined
        }

        setStatus("loading");
        const controller = new AbortController();
        const timer = setTimeout(async() => {
            try {
                const result = await translateText({
                    text,
                    source: direction.source,
                    target: direction.target,
                    signal: controller.signal
                });
                setTranslation(result);
                setStatus("idle");
            } catch (error) {
                if(error.name !== 'AbortError'){
                    setTranslation("");
                    setStatus("error");
                }
            }
        }, 700);

        return () => {
            clearTimeout(timer);
            controller.abort();
        }
    }, [text, attempt, direction]);

    const swap = useCallback(() => {
        if(status === "idle" && translation){
            skipNextRequest.current = translation.length <= MAX_CHARS;
            setText(translation.slice(0, MAX_CHARS));
            setTranslation(text);

        }
        setDirection(({ source, target }) => ({ source: target, target: source }));
    }, [status, text, translation]);

    const clear = useCallback(() => {
        setText("");
        setTranslation("");
    }, []);
    const retry = useCallback(() => setAttempt((value) => value + 1), []);

    return {text, setText, translation, direction, status, swap, clear, retry}
}