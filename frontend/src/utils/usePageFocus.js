import { useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';


export function usePageFocus(title) {
    const headingRef = useRef(null);
    const { key } = useLocation();

    useEffect(() => {
        document.title = title === 'Traductor castellano–leonés' ? 'Legia' : `${title} | Legia`;
        if (key !== 'default') headingRef.current?.focus();
    }, [title, key]);

    return headingRef;
}