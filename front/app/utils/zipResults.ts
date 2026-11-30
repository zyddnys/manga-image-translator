import { zip } from "fflate";

/** Bundle translated images into a .zip, keeping their relative folder paths, and trigger a download. */
export const downloadResultsZip = async (
  results: { path: string; blob: Blob }[],
  zipName = "translated.zip"
): Promise<void> => {
  const entries: Record<string, [Uint8Array, { level: 0 }]> = {};
  for (const { path, blob } of results) {
    const pngPath = path.replace(/\.[^./]+$/, "") + ".png";
    // PNGs are already compressed; store them as-is for speed.
    entries[pngPath] = [new Uint8Array(await blob.arrayBuffer()), { level: 0 }];
  }
  const data = await new Promise<Uint8Array>((resolve, reject) =>
    zip(entries, (err, out) => (err ? reject(err) : resolve(out)))
  );
  downloadBlob(new Blob([data], { type: "application/zip" }), zipName);
};

export const downloadBlob = (blob: Blob, fileName: string): void => {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
};
