import { imageMimeTypes } from "@/config";

/** Relative path of a file (folder/sub/001.png), falling back to its name. Used as the unique key. */
export const fileKey = (file: File): string =>
  (file as File & { relPath?: string }).relPath || file.webkitRelativePath || file.name;

const withRelPath = (file: File, relPath: string): File => {
  Object.defineProperty(file, "relPath", { value: relPath.replace(/^\/+/, "") });
  return file;
};

export const isImage = (file: File): boolean =>
  imageMimeTypes.includes(file.type) || /\.(png|jpe?g|bmp|webp)$/i.test(file.name);

const readAllEntries = (reader: FileSystemDirectoryReader): Promise<FileSystemEntry[]> =>
  new Promise((resolve, reject) => {
    const all: FileSystemEntry[] = [];
    const readBatch = () =>
      reader.readEntries((batch) => {
        if (batch.length === 0) return resolve(all);
        all.push(...batch);
        readBatch(); // readEntries returns at most ~100 entries per call
      }, reject);
    readBatch();
  });

const collectEntry = async (entry: FileSystemEntry): Promise<File[]> => {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) =>
      (entry as FileSystemFileEntry).file(resolve, reject)
    );
    return [withRelPath(file, entry.fullPath)];
  }
  if (entry.isDirectory) {
    const children = await readAllEntries((entry as FileSystemDirectoryEntry).createReader());
    const nested = await Promise.all(children.map(collectEntry));
    return nested.flat();
  }
  return [];
};

/** Collect image files from a drop event, recursing into dropped folders and keeping their relative paths. */
export const filesFromDrop = async (dataTransfer: DataTransfer): Promise<File[]> => {
  const entries = Array.from(dataTransfer.items || [])
    .filter((item) => item.kind === "file")
    .map((item) => item.webkitGetAsEntry?.())
    .filter((entry): entry is FileSystemEntry => !!entry);

  const files = entries.length
    ? (await Promise.all(entries.map(collectEntry))).flat()
    : Array.from(dataTransfer.files || []);

  return files
    .filter(isImage)
    .sort((a, b) => fileKey(a).localeCompare(fileKey(b), undefined, { numeric: true }));
};
