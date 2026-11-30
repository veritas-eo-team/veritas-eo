type Logo = { src: string; alt: string; height: string };

/**
 * Organiser marks, monochrome black: the three IEEE Tunisia chapter marks and
 * the ISSATM Student Branch logo. All four files are black artwork on a
 * transparent background, so they sit directly on the paper.
 *
 * Heights differ per mark because their aspect ratios do: the society
 * wordmarks are stacked and narrow, the GRSS badge is a squat oval, and the
 * student branch lockup is a long horizontal line. One shared height would
 * leave the badge and the branch mark at half the optical size of the rest.
 */
const LOGOS: Logo[] = [
  {
    src: "/logos/sps.png",
    alt: "IEEE Signal Processing Society, Tunisia Chapter",
    height: "h-12",
  },
  {
    src: "/logos/cis.png",
    alt: "IEEE Computational Intelligence Society, Tunisia Chapter",
    height: "h-10",
  },
  {
    src: "/logos/grss.png",
    alt: "IEEE Geoscience and Remote Sensing Society, Tunisia Section Chapter",
    height: "h-14",
  },
  {
    src: "/logos/ieee-issatm-sb.png",
    alt: "IEEE ISSATM Student Branch",
    height: "h-8",
  },
];

export default function LogoStrip() {
  return (
    <div className="border-b border-[color:var(--edge)] bg-paper">
      <div className="page flex flex-col gap-5 py-5 sm:flex-row sm:items-center sm:justify-between sm:gap-8">
        <p className="eyebrow shrink-0 !text-ink">Team QUEEN · IEEE ISSATM SB</p>
        <ul className="flex flex-wrap items-center gap-x-9 gap-y-4">
          {LOGOS.map((logo) => (
            <li key={logo.src}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={logo.src}
                alt={logo.alt}
                className={`block w-auto object-contain [filter:brightness(0)] ${logo.height}`}
              />
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
