/** A static export: `next build` writes web/out, which the API (or any static host) serves. */
const nextConfig = {
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
  reactStrictMode: true,
};

export default nextConfig;
