export function Logo({ size = 16 }: { size?: number }) {
    return <img className="logo" src="/logo.svg" height={size} alt="" />;
}
