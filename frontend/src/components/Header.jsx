import { Link } from "react-router-dom";

export default function Header(){
    return (
        <header className="grid grid-cols-[1fr_auto] bg-bg">
            <Link
                className="col-start-2 row-start-1 mr-[var(--gutter-right)] inline-flex min-h-11 items-center self-start rounded-ui px-1 font-display text-[2rem] leading-none tracking-wide text-accent no-underline mt-3"
                to="/"
                aria-label="Legia, ir al traductor"
            >
                Legia
            </Link>
        </header>
    )
}