import { LANGUAGES, MAX_CHARS } from "../services/translator";
import {useTranslator} from '../hooks/useTranslator';
import Button from "./Button";
import { CheckIcon, CopyIcon, SwapIcon, TrashIcon } from "./Icons";
import { useRef, useState } from "react";

const LANGUAGE_LABEL = 'text-[1.3125rem] font-bold text-accent md:pl-6';
const PANE = 'flex min-w-0 flex-col rounded-ui border border-solid';
const PANE_BODY =
  'h-44 w-full flex-auto overflow-y-auto whitespace-pre-wrap rounded-ui border-0 bg-transparent p-4 font-inherit text-[1.3125rem] leading-[1.55] text-fg [overflow-wrap:anywhere] focus-visible:-outline-offset-3 md:h-72 md:p-6';
const PANE_FOOTER = 'flex items-center justify-between gap-3 py-2 pl-4 pr-3 md:pl-6';

export default function Translator(){
    const {text, setText, translation, direction, status, swap, clear, retry} = useTranslator();
    const [announcement, setAnnouncement] = useState('');
    const [turned, setTurned] = useState(false);
    const [copied, setCopied] = useState(false);
    const source = LANGUAGES[direction.source];
    const target = LANGUAGES[direction.target];
    const inputRef = useRef(null);
    const outputRef = useRef(null);
    const copiedTimer = useRef(null);
    const count = text.length;
    const atLimit = count >= MAX_CHARS;
    const hasText = count > 0;
    const hasTranslation = translation.length > 0;
    
    const onSwap = () => {
        swap();
        setTurned((value) => !value);
        setCopied(false);
        setAnnouncement(`Ahora traduces de ${target.name.toLowerCase()} a ${source.name.toLowerCase()}.`);
    };

    const onChange = (event) => {
        const next = event.target.value;
        if (next.length >= MAX_CHARS && text.length < MAX_CHARS) {
            setAnnouncement(`Has llegado al límite de ${MAX_CHARS} caracteres.`);
        }
        setText(next);
    };

    
    const onClear = () => {
        clear();
        setCopied(false);
        setAnnouncement('Texto borrado.');
        inputRef.current.focus();
    };

    const onCopy = async () => {
        try {
            await navigator.clipboard.writeText(translation);
            setCopied(true);
            setAnnouncement('Traducción copiada.');
            clearTimeout(copiedTimer.current);
            copiedTimer.current = setTimeout(() => setCopied(false), 2000);
        } catch {
            const range = document.createRange();
            range.selectNodeContents(outputRef.current);
            const selection = window.getSelection();
            selection.removeAllRanges();
            selection.addRange(range);
            setAnnouncement('No se ha podido copiar. La traducción queda seleccionada: pulsa Ctrl+C o Cmd+C.');
        }
    };

    return (
        <section className="grid gap-3" aria-label="Traductor">
            <div className="relative grid min-h-11 grid-cols-2 items-center gap-[calc(2.75rem+1rem)] md:gap-4">
                <label className={LANGUAGE_LABEL} htmlFor="translator-input">
                    {source.name}
                </label>
                <Button
                    className="absolute left-1/2 -translate-x-1/2 !border-accent !text-accent"
                    onClick={onSwap}
                    aria-label={`Cambiar idiomas: traducir de ${target.name.toLowerCase()} a ${source.name.toLowerCase()}`}
                >
                    <SwapIcon className={`transition-transform ${turned ? 'rotate-180' : ''}`} />
                </Button>
                <span className={`${LANGUAGE_LABEL} text-right md:text-left`} id="translator-output-label">
                    {target.name}
                </span>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 md:gap-4">
                <div className={`${PANE} border-line bg-surface focus-within:border-accent`}>
                    <textarea
                        id="translator-input"
                        ref={inputRef}
                        className={`${PANE_BODY} block resize-none placeholder:text-muted placeholder:opacity-100`}
                        lang={source.htmlLang}
                        value={text}
                        onChange={onChange}
                        maxLength={MAX_CHARS}
                        placeholder={`Escribe aquí en ${source.name.toLowerCase()}`}
                        aria-describedby="translator-count"
                        spellCheck={direction.source === 'es'}
                    />
                    <div className={PANE_FOOTER}>
                        <p
                            id="translator-count"
                            className={`m-0 text-base tabular-nums ${count >= 450 ? 'font-bold text-gold-text' : 'text-muted'}`}
                        >
                            <span className="sr-only">Caracteres usados: </span>
                            {count} / {MAX_CHARS}
                            {atLimit && <span>Límite alcanzado</span>}
                        </p>
                         <Button onClick={onClear} disabled={!hasText}>
                            <TrashIcon/>
                            Borrar
                         </Button>
                    </div>
                </div>
                <div className={`${PANE} border-line-soft bg-read`}>
                    <div
                        id="translator-output"
                        ref={outputRef}
                        className={`${PANE_BODY} ${status === 'loading' ? 'text-muted' : ''}`}
                        role="region"
                        aria-labelledby="translator-output-label"
                        aria-live="polite"
                        aria-busy={status === 'loading'}
                        lang={target.htmlLang}
                        tabIndex={hasTranslation ? 0 : undefined}
                    >
                    {hasTranslation && translation}
                    {!hasTranslation && status !== 'error' && (
                        <span className="text-muted" lang="es">
                            {status === 'loading' ? 'Traduciendo…' : 'La traducción aparecerá aquí'}
                        </span>
                    )}
                    {status === 'error' && (
                        <span id="translator-error" className="text-lg text-fg" lang="es">
                            No se ha podido traducir el texto. Comprueba tu conexión y vuelve a intentarlo.
                        </span>
                    )}
                    </div>
                    <div className={PANE_FOOTER}>
                        <p className="m-0 text-base text-muted">
                            {status === 'loading' && hasTranslation ? 'Traduciendo…' : ''}
                        </p>
                        {status === 'error' ? (
                            <Button onClick={retry}>Reintentar</Button>
                        ) : (
                            <Button onClick={onCopy} disabled={!hasTranslation}>
                            {copied ? <CheckIcon /> : <CopyIcon />}
                            {copied ? 'Copiada' : 'Copiar'}
                            </Button>
                        )}
                    </div>
                </div>
            </div>
            <p className="sr-only" role="status">
                {announcement}
            </p>
        </section>
    )
}