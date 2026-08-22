/** @type {import('next').NextConfig} */
const nextConfig = {
  // Static export: `next build` outputs a fully static site to `out/`.
  // The app is client-rendered and talks to the backend over HTTP, so it needs
  // no server runtime — this lets it deploy free on any static host (Cloudflare
  // Pages) with no serverless functions. `next dev` is unaffected.
  output: "export",
  images: {
    // Static export has no image-optimization server, so serve images as-is.
    unoptimized: true,
    remotePatterns: [
      {
        protocol: "https",
        hostname: "images.unsplash.com",
      },
    ],
  },
};

export default nextConfig;
