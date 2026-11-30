import React from "react";
import { Icon } from "@iconify/react";
import { fetchStatusText } from "@/utils/fetchStatusText";
import type { FileStatus } from "@/types";
import PreviewImage from "./PreviewImage";
import { fileKey } from "@/utils/fileKey";
import { downloadBlob, downloadResultsZip } from "@/utils/zipResults";
export interface ImageHandlingAreaProps {
  files: File[];
  fileStatuses: Map<string, FileStatus>;
  isProcessing: boolean;
  isProcessingAllFinished: boolean;

  handleFileChange: (e: React.ChangeEvent<HTMLInputElement>) => void;
  handleDrop: (e: React.DragEvent<HTMLLabelElement>) => void;
  handleSubmit: () => void;
  clearForm: () => void;
  removeFile: (fileName: string) => void;
}

/**
 * ファイルのアップロードやプレビュー、翻訳開始ボタンをまとめたコンポーネント
 */
export const ImageHandlingArea: React.FC<ImageHandlingAreaProps> = ({
  files,
  fileStatuses,
  isProcessing,
  isProcessingAllFinished,
  handleFileChange,
  handleDrop,
  handleSubmit,
  clearForm,
  removeFile,
}) => {
  const [zipping, setZipping] = React.useState(false);
  const finished = files
    .map((file) => ({ path: fileKey(file), blob: fileStatuses.get(fileKey(file))?.result }))
    .filter((r): r is { path: string; blob: Blob } => r.blob instanceof Blob);
  const failedCount = files.filter((f) => fileStatuses.get(fileKey(f))?.status === "error").length;

  const downloadAll = async () => {
    setZipping(true);
    try {
      // Name the zip after the top-level folder when everything came from one folder
      const roots = new Set(finished.map((r) => r.path.split("/")[0]));
      const single = roots.size === 1 && finished[0]?.path.includes("/");
      await downloadResultsZip(finished, `${single ? [...roots][0] : "manga"}-translated.zip`);
    } finally {
      setZipping(false);
    }
  };
  return (
    <div className="space-y-4 max-w-[1200px] mx-auto">
      {!isProcessing && !isProcessingAllFinished && (
        <form>
          {/* Upload area */}
          <label
            htmlFor="file"
            className="block p-4 border-2 border-dashed border-gray-300 rounded-lg"
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
            onDragEnter={(e) => e.preventDefault()}
            onDragLeave={(e) => e.preventDefault()}
          >
            <div className="text-center p-8">
              <Icon
                icon="carbon:cloud-upload"
                className="w-8 h-8 mx-auto text-gray-500"
              />
              <div className="mt-2 text-gray-600">
                Drop images or whole folders here, or click to select images
              </div>
              <div className="mt-3">
                <button
                  type="button"
                  className="px-4 py-2 text-sm bg-gray-100 border border-gray-300 rounded-md hover:bg-gray-200"
                  onClick={(e) => {
                    e.preventDefault();
                    document.getElementById("folder")?.click();
                  }}
                >
                  Select folder…
                </button>
              </div>
            </div>
            <input
              id="file"
              type="file"
              multiple
              accept="image/png,image/jpeg,image/bmp,image/webp"
              className="hidden"
              onChange={handleFileChange}
            />
          </label>
          <input
            id="folder"
            type="file"
            multiple
            className="hidden"
            onChange={handleFileChange}
            {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
          />
        </form>
      )}
      {/* Image grid */}
      {files.length > 0 && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mt-8">
            {files.map((file) => {
              const key = fileKey(file);
              const status = fileStatuses.get(key);
              return (
                <div key={key} className="relative">
                  <div className="relative w-full min-h-[400px] max-h-[600px] group">
                    {/* Delete button - displayed when uploading */}
                    {!isProcessing && !isProcessingAllFinished && (
                      <button
                        type="button"
                        onClick={() => removeFile(key)}
                        className="absolute top-2 right-2 z-10 p-2 bg-red-500 rounded-lg text-white opacity-75 group-hover:opacity-100 transition-opacity hover:bg-red-600 focus:outline-none focus:ring-2 focus:ring-red-500 focus:ring-offset-2"
                      >
                        <Icon icon="carbon:trash-can" className="w-5 h-5" />
                      </button>
                    )}

                    <PreviewImage
                      file={file}
                      result={status?.result as File | null}
                    />

                    {/* Status overlay */}
                    {status && status.status !== "finished" && (
                      <div className="absolute inset-0 bg-black/50 flex items-center justify-center rounded-lg">
                        <div className="text-white text-center px-6 py-3 text-lg">
                          {fetchStatusText(
                            status.status,
                            status.progress,
                            status.queuePos,
                            status.error
                          )}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* File info */}
                  <div className="mt-3 flex justify-between items-center px-2">
                    <div className="text-base truncate max-w-[70%] text-gray-700" title={key}>
                      {key}
                    </div>
                    {status?.error ? (
                      <div className="text-red-500 text-base flex items-center">
                        <Icon icon="carbon:warning" className="w-5 h-5 mr-1" />
                        Error
                      </div>
                    ) : status?.status === "finished" && status.result ? (
                      <button
                        type="button"
                        title="Download this page"
                        className="text-green-600 flex items-center gap-1 hover:text-green-800"
                        onClick={() =>
                          downloadBlob(status.result as Blob, key.split("/").pop()!.replace(/\.[^.]+$/, "") + ".png")
                        }
                      >
                        <Icon icon="carbon:checkmark" className="w-5 h-5" />
                        <Icon icon="carbon:download" className="w-5 h-5" />
                      </button>
                    ) : null}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Submit button */}
          {!isProcessing && !isProcessingAllFinished && (
            <button
              type="button"
              className="w-full mt-8 py-4 px-6 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-lg"
              disabled={files.length === 0}
              onClick={handleSubmit}
            >
              Translate All Images
            </button>
          )}
          {finished.length > 0 && (
            <button
              type="button"
              onClick={downloadAll}
              disabled={zipping}
              className="w-full mt-8 py-4 px-6 bg-green-600 text-white rounded-lg hover:bg-green-700 transition-colors text-lg disabled:opacity-60"
            >
              {zipping
                ? "Preparing .zip…"
                : `Download all (${finished.length} of ${files.length}${failedCount ? `, ${failedCount} failed` : ""}) as .zip`}
            </button>
          )}
          {isProcessingAllFinished && (
            <button
              onClick={clearForm}
              className="w-full mt-8 py-4 px-6 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-lg"
            >
              Start Over
            </button>
          )}
        </>
      )}
    </div>
  );
};
