import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { AlertCircle, CheckCircle2, ImagePlus, RotateCcw, Upload } from 'lucide-react';

export interface ValidatedUpload {
  file: File;
  previewUrl: string;
  width: number;
  height: number;
}

interface ImageDropzoneProps {
  selected: ValidatedUpload | null;
  validationError: string | null;
  isBusy: boolean;
  hasTrainedModel: boolean;
  onFileValidated: (upload: ValidatedUpload) => void;
  onValidationError: (message: string) => void;
  onReset: () => void;
  onAnalyze: () => void;
  onInspectFeaturesOnly: () => void;
}

const ALLOWED_MIME = new Set(['image/jpeg', 'image/png', 'image/jpg']);
const ALLOWED_EXT = /\.(jpg|jpeg|png)$/i;
const MAX_SIZE_BYTES = 10 * 1024 * 1024;
const MIN_DIM = 64;

export function ImageDropzone({
  selected,
  validationError,
  isBusy,
  hasTrainedModel,
  onFileValidated,
  onValidationError,
  onReset,
  onAnalyze,
  onInspectFeaturesOnly,
}: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const validateFile = (file: File) => {
    if (!ALLOWED_MIME.has(file.type) && !ALLOWED_EXT.test(file.name)) {
      onValidationError(
        `Unsupported file format (${file.name}). Please select a JPG, JPEG, or PNG image.`
      );
      return;
    }
    if (file.size === 0) {
      onValidationError('Selected file is empty (0 bytes).');
      return;
    }
    if (file.size > MAX_SIZE_BYTES) {
      onValidationError('File exceeds the 10 MB maximum upload limit.');
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      if (img.naturalWidth < MIN_DIM || img.naturalHeight < MIN_DIM) {
        URL.revokeObjectURL(objectUrl);
        onValidationError(
          `Image resolution (${img.naturalWidth}×${img.naturalHeight} px) is below the ${MIN_DIM}×${MIN_DIM} px minimum.`
        );
        return;
      }
      onFileValidated({
        file,
        previewUrl: objectUrl,
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      onValidationError('Could not decode image file. The image may be corrupted.');
    };
    img.src = objectUrl;
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) validateFile(file);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) validateFile(file);
  };

  const formatBytes = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-slate-900">
            Leaf Specimen Upload
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Upload a single plant leaf photograph (JPG, JPEG, or PNG, max 10 MB, min 64×64 px).
          </p>
        </div>
        {selected && (
          <button
            type="button"
            onClick={() => {
              if (inputRef.current) inputRef.current.value = '';
              onReset();
            }}
            disabled={isBusy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        onChange={handleInputChange}
        className="hidden"
        aria-label="Upload leaf image file"
      />

      {!selected ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors ${
            isDragging
              ? 'border-emerald-600 bg-emerald-50/70'
              : 'border-slate-300 bg-[#F8FAF8] hover:border-emerald-600 hover:bg-emerald-50/30'
          }`}
        >
          <div className="mx-auto w-12 h-12 rounded-xl bg-emerald-100 text-emerald-800 flex items-center justify-center mb-4">
            <ImagePlus className="w-6 h-6" />
          </div>
          <p className="text-sm font-medium text-slate-900">
            Drag and drop a leaf image here, or click to browse
          </p>
          <p className="text-xs text-slate-500 mt-1.5">
            Supported formats: JPG, JPEG, PNG · Recommended framing: single leaf on neutral background
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
          <div className="md:col-span-6 bg-slate-50 border border-slate-200 rounded-lg overflow-hidden aspect-[4/3] flex items-center justify-center">
            <img
              src={selected.previewUrl}
              alt={`Uploaded leaf preview: ${selected.file.name}`}
              className="w-full h-full object-contain"
              referrerPolicy="no-referrer"
            />
          </div>

          <div className="md:col-span-6 space-y-4">
            <div className="space-y-2.5 text-sm">
              <div className="flex items-center justify-between py-2 border-b border-slate-100">
                <span className="text-slate-500">File Name</span>
                <span className="font-medium text-slate-900 truncate max-w-[220px]" title={selected.file.name}>
                  {selected.file.name}
                </span>
              </div>
              <div className="flex items-center justify-between py-2 border-b border-slate-100">
                <span className="text-slate-500">Dimensions</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {selected.width} × {selected.height} px
                </span>
              </div>
              <div className="flex items-center justify-between py-2 border-b border-slate-100">
                <span className="text-slate-500">Payload Size</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {formatBytes(selected.file.size)}
                </span>
              </div>
              <div className="flex items-center justify-between py-2 border-b border-slate-100">
                <span className="text-slate-500">Validation Status</span>
                <span className="inline-flex items-center gap-1.5 text-emerald-800 font-medium">
                  <CheckCircle2 className="w-4 h-4" />
                  Valid Image
                </span>
              </div>
            </div>

            <div className="pt-2 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onAnalyze}
                disabled={isBusy || !hasTrainedModel}
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-emerald-800 hover:bg-emerald-900 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0"
              >
                <Upload className="w-4 h-4" />
                {isBusy ? 'Analyzing Specimen...' : 'Analyze Leaf'}
              </button>

              {!hasTrainedModel && (
                <button
                  type="button"
                  onClick={onInspectFeaturesOnly}
                  disabled={isBusy}
                  className="inline-flex items-center justify-center px-4 py-2.5 text-sm font-medium text-emerald-900 bg-emerald-50 border border-emerald-200 hover:bg-emerald-100 rounded-lg transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  Extract Features Only
                </button>
              )}

              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                disabled={isBusy}
                className="inline-flex items-center justify-center px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                Replace File
              </button>
            </div>
          </div>
        </div>
      )}

      {validationError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 p-3.5 rounded-lg bg-rose-50 border border-rose-200 text-sm text-rose-900"
        >
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-rose-700" />
          <span>{validationError}</span>
        </div>
      )}
    </div>
  );
}
