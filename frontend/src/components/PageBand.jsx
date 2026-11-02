import { forwardRef } from 'react';

const STRIPE = '0.4375rem';
const PENDON = {
    paddingBottom: `calc(${STRIPE} * 3)`,
    background: `linear-gradient(to top,
        #c9a227 0, #c9a227 ${STRIPE},
        #fff ${STRIPE}, #fff calc(${STRIPE} * 2),
        #c9a227 calc(${STRIPE} * 2), #c9a227 calc(${STRIPE} * 3),
        #7a1128 calc(${STRIPE} * 3))`,
    clipPath: 'polygon(0 0, 100% 0, calc(100% - var(--farpa)) 50%, 100% 100%, 0 100%)',
};

const PageBand = forwardRef(function PageBand({ title, children }, ref) {
    return (
        <div style={PENDON}>
            <div className="gutter flex flex-col gap-1 py-6">
                <h1
                    className="m-0 max-w-[calc(100%-var(--farpa))] text-balance font-display text-[clamp(1.875rem,1.45rem+1.9vw,2.75rem)] font-normal leading-[1.1] text-white focus:outline-none"
                    ref={ref}
                    tabIndex={-1}
                >
                    {title}
                </h1>
                {children && (
                    <p className="m-0 max-w-[calc(100%-var(--farpa))] text-on-band-muted">{children}</p>
                )}
            </div>
        </div>
    );
});

export default PageBand;
