declare module "*.woff2" {
  const url: string;
  export default url;
}
declare module "*.svg" {
  const url: string;
  export default url;
}

// frontend/src/api/client.ts reads Vite's import.meta.env. Only its types are
// imported here, so this declaration is all the video project needs.
interface ImportMeta {
  readonly env: Record<string, string | undefined>;
}
