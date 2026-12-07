// ---------------------------------------------------------------------------
// Model + preprocessing config for orchid_bmea_vit_plus.tflite
//
// Taken from the training notebook (orchid_bmeavit_kaggle.ipynb):
//   eval_transform = Resize((64, 64)) -> ToTensor() -> Normalize([0.5]*3, [0.5]*3)
// i.e. plain (aspect-squashing) resize to 64x64, RGB, pixel/255, then (x - 0.5) / 0.5,
// which maps every channel to the range [-1, 1]. Layout is NCHW float32.
// ---------------------------------------------------------------------------
export const INPUT_SIZE = 64;
export const NUM_CLASSES = 72;

export const MEAN: [number, number, number] = [0.5, 0.5, 0.5];
export const STD: [number, number, number] = [0.5, 0.5, 0.5];

// UI behaviour
export const MIN_CONFIDENCE = 0.4; // below this we show "Point at an orchid"
export const SMOOTHING = 0.6; // 0 = no smoothing, closer to 1 = steadier but slower
