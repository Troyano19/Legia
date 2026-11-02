import PageBand from "../components/PageBand";
import Translator from "../components/Translator";
import { usePageFocus } from "../utils/usePageFocus";

const TITLE = 'Traductor castellano–leonés';


export default function LandingPage(){
    const headingRef = usePageFocus(TITLE);
    
    return(
        <>
            <PageBand ref={headingRef} title={TITLE}>
                Gratis y sin registro.
            </PageBand>
            <div className="gutter py-6">
                <Translator/>
            </div>
        </>
    )
}