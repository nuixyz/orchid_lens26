import React, { useCallback, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Linking,
  Pressable,
  StatusBar,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameOutput,
} from 'react-native-vision-camera';
import { useResizer } from 'react-native-vision-camera-resizer';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { scheduleOnRN } from 'react-native-worklets';

import { CLASS_NAMES } from './src/classes';
import {
  INPUT_SIZE,
  MEAN,
  MIN_CONFIDENCE,
  NUM_CLASSES,
  SMOOTHING,
  STD,
} from './src/config';

type Prediction = { index: number; name: string; prob: number };

export default function App() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const model = useTensorflowModel(
    require('./assets/model/orchid_bmea_vit_plus.tflite'),
    []
  );

  // Frame -> 64x64 RGB uint8 (HWC, interleaved), done on the GPU.
  const { resizer } = useResizer({
    width: INPUT_SIZE,
    height: INPUT_SIZE,
    channelOrder: 'rgb',
    dataType: 'uint8',
    scaleMode: 'cover',
    pixelLayout: 'interleaved',
  });

  const [top, setTop] = useState<Prediction[]>([]);
  const smoothed = useRef<Float32Array>(new Float32Array(NUM_CLASSES));

  // Runs on the JS thread; receives softmax probabilities from the worklet.
  const onProbs = useCallback((probs: number[]) => {
    const s = smoothed.current;
    for (let i = 0; i < NUM_CLASSES; i++) {
      s[i] = SMOOTHING * s[i] + (1 - SMOOTHING) * probs[i];
    }
    const idx = Array.from({ length: NUM_CLASSES }, (_, i) => i)
      .sort((a, b) => s[b] - s[a])
      .slice(0, 3);
    setTop(idx.map((i) => ({ index: i, name: CLASS_NAMES[i], prob: s[i] })));
  }, []);

  const frameOutput = useFrameOutput({
    pixelFormat: 'yuv',
    dropFramesWhileBusy: true,
    enablePhysicalBufferRotation: true, // upright frames, like a photo
    onFrame(frame) {
      'worklet';
      if (model.state !== 'loaded' || resizer == null) {
        frame.dispose();
        return;
      }

      const resized = resizer.resize(frame);
      frame.dispose();
      const rgb = new Uint8Array(resized.getPixelBuffer());
      resized.dispose();

      const plane = INPUT_SIZE * INPUT_SIZE;
      if (rgb.length !== plane * 3) return; // unexpected layout, skip frame

      // HWC uint8 -> NCHW float32, normalized (model expects NCHW).
      const input = new Float32Array(plane * 3);
      for (let i = 0; i < plane; i++) {
        const p = i * 3;
        input[i] = (rgb[p] / 255 - MEAN[0]) / STD[0];
        input[plane + i] = (rgb[p + 1] / 255 - MEAN[1]) / STD[1];
        input[2 * plane + i] = (rgb[p + 2] / 255 - MEAN[2]) / STD[2];
      }

      const outputs = model.model.runSync([input.buffer]);
      const logits = new Float32Array(outputs[0]!);

      // Softmax (output is raw logits).
      let max = -Infinity;
      for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
      let sum = 0;
      const probs = new Array<number>(logits.length);
      for (let i = 0; i < logits.length; i++) {
        const e = Math.exp(logits[i] - max);
        probs[i] = e;
        sum += e;
      }
      for (let i = 0; i < probs.length; i++) probs[i] /= sum;

      scheduleOnRN(onProbs, probs);
    },
  });

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>Camera access needed</Text>
        <Text style={styles.sub}>
          The app identifies orchids from the live camera feed.
        </Text>
        <Pressable style={styles.button} onPress={requestPermission}>
          <Text style={styles.buttonText}>Grant permission</Text>
        </Pressable>
        <Pressable onPress={() => Linking.openSettings()}>
          <Text style={styles.link}>Open settings</Text>
        </Pressable>
      </View>
    );
  }

  if (device == null) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>No camera found</Text>
      </View>
    );
  }

  const best = top[0];
  const confident = best != null && best.prob >= MIN_CONFIDENCE;

  return (
    <View style={styles.fill}>
      <StatusBar barStyle="light-content" />
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        outputs={[frameOutput]}
      />

      {model.state === 'loading' && (
        <View style={styles.loading}>
          <ActivityIndicator color="#fff" />
          <Text style={styles.loadingText}>Loading model…</Text>
        </View>
      )}
      {model.state === 'error' && (
        <View style={styles.loading}>
          <Text style={styles.loadingText}>
            Model failed to load: {String(model.error)}
          </Text>
        </View>
      )}

      <View style={styles.card}>
        {confident ? (
          <>
            <Text style={styles.name} numberOfLines={2}>
              {best.name}
            </Text>
            <View style={styles.barTrack}>
              <View style={[styles.barFill, { width: `${best.prob * 100}%` }]} />
            </View>
            <Text style={styles.conf}>{(best.prob * 100).toFixed(1)}% confidence</Text>
            {top.slice(1).map((p) => (
              <Text key={p.index} style={styles.alt} numberOfLines={1}>
                {p.name} · {(p.prob * 100).toFixed(1)}%
              </Text>
            ))}
          </>
        ) : (
          <Text style={styles.hint}>Point the camera at an orchid</Text>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  fill: { flex: 1, backgroundColor: '#000' },
  center: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
    backgroundColor: '#111',
  },
  title: { color: '#fff', fontSize: 20, fontWeight: '600', marginBottom: 8 },
  sub: { color: '#aaa', textAlign: 'center', marginBottom: 20 },
  button: {
    backgroundColor: '#a855f7',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
    marginBottom: 12,
  },
  buttonText: { color: '#fff', fontWeight: '600' },
  link: { color: '#c084fc' },
  loading: {
    position: 'absolute',
    top: 70,
    alignSelf: 'center',
    flexDirection: 'row',
    gap: 8,
    backgroundColor: 'rgba(0,0,0,0.6)',
    padding: 10,
    borderRadius: 10,
  },
  loadingText: { color: '#fff' },
  card: {
    position: 'absolute',
    left: 16,
    right: 16,
    bottom: 40,
    padding: 16,
    borderRadius: 16,
    backgroundColor: 'rgba(0,0,0,0.65)',
  },
  name: { color: '#fff', fontSize: 22, fontWeight: '700' },
  barTrack: {
    height: 6,
    borderRadius: 3,
    backgroundColor: 'rgba(255,255,255,0.2)',
    marginTop: 10,
    overflow: 'hidden',
  },
  barFill: { height: 6, backgroundColor: '#a855f7' },
  conf: { color: '#ddd', marginTop: 6, marginBottom: 6 },
  alt: { color: '#aaa', fontSize: 13, marginTop: 2 },
  hint: { color: '#ddd', fontSize: 16, textAlign: 'center' },
});
