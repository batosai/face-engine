# @jrmc/face-engine

Detect faces, generate face embeddings, and compare them locally in Node.js.

| Method | Use it to | Returns |
| --- | --- | --- |
| [`detect(image)`](#detect-faces) | Locate faces and draw overlays or crop portraits | A bounding box, a detection score, and five landmarks per face |
| [`analyze(image)`](#generate-face-embeddings) | Generate embeddings to store or compare later | Each detection with a normalized embedding |
| [`compare(a, b)`](#compare-face-embeddings) | Score the similarity of two faces | A cosine similarity score from −1 to 1 |

Face Engine's code is licensed under the [MIT License](LICENSE). The separately downloaded [model weights](licenses/models/README.md) retain their upstream licenses.

## Install

```sh
npm install @jrmc/face-engine
```

The npm package selects its native addon through optional dependencies. See the [usage guide](docs/usage.md) for setting up the models, processing photos, and storing embeddings in your application.

## Use the API

Initialize the engine with a model manifest. Follow the [usage guide](docs/usage.md) to prepare the models. Both image methods accept a JPEG or PNG path, encoded image bytes, or a packed RGB frame. They return an empty array when no faces are found.

```js
import { FaceEngine } from '@jrmc/face-engine'

const engine = await FaceEngine.create({ manifest: './profiles/yunet-sface.json' })
```

Run the following examples with that engine. Call `await engine.close()` in a `finally` block when you are done.

### Detect faces

Use `detect()` to get face geometry with a detection-only manifest or a full recognition profile. Coordinates are in pixels in the orientation-corrected image.

```js
const detections = await engine.detect('./photos/group.jpg')

for (const { box, detectionScore, landmarks } of detections) {
  console.log({ box, detectionScore, landmarks })
}
```

### Generate face embeddings

Use `analyze()` to get the same geometry plus an embedding for each face. The [`yunet-sface` profile](profiles/yunet-sface.json) produces a normalized 128-value `Float32Array`. Keep the associated `spaceId` when storing an embedding. It identifies the model weights and alignment recipe. A manifest without a recognizer makes `analyze()` reject with `MODEL_INCOMPATIBLE`.

```js
const faces = await engine.analyze('./photos/group.jpg')

for (const { box, embedding } of faces) {
  console.log(box, embedding.spaceId, embedding.values.length)
}
```

### Compare face embeddings

Pass two `embedding` objects to `compare()`. The method is synchronous, so you can also compare embeddings you previously stored. Both embeddings must share the same `spaceId`.

```js
const first = await engine.analyze('./photos/portrait-a.jpg')
const second = await engine.analyze('./photos/portrait-b.jpg')

if (first.length !== 1 || second.length !== 1) {
  throw new Error('Expected exactly one face in each portrait')
}

const similarity = engine.compare(first[0].embedding, second[0].embedding)
console.log(similarity)
```

Higher scores indicate more similar embeddings. Your application chooses its own identity threshold. Different embedding spaces, invalid vectors, and zero norms cause `INCOMPATIBLE_EMBEDDING`.

From a source checkout, you can also run the comparison script. Pass a third argument to select another manifest.

```sh
npm run compare -- photos/portrait-a.jpg photos/portrait-b.jpg
```

## Project layout

| Path | Purpose |
| --- | --- |
| `crates/face-core/` | Rust engine. Decodes images, detects faces with YuNet, aligns them, and generates embeddings with ONNX Runtime. |
| `crates/face-napi/` | NAPI-RS binding. Exposes the Rust engine and converts its results into JavaScript objects. |
| `src/index.ts` | Public TypeScript API. Starts the engine, manages the bounded request queue, and handles shutdown. |
| `src/detection-worker.ts` | Node.js worker that owns the Rust engine and processes requests off the main thread. |
| `scripts/` | Development tools for checking ONNX graphs, comparing photos, benchmarking, and packaging. |
| `tests/` | Node.js integration tests for the engine API. |
| `profiles/` | Versioned manifests that specify the ONNX files and their SHA-256 hashes. |
| `models/`, `photos/` | Local ONNX weights and test photos. Git ignores both directories. |

The Cargo and npm manifests and lockfiles are at the repository root. Cargo builds into `target/`. NAPI-RS writes the `.node` addon, its ESM loader, and its declarations to `build/`. TypeScript compiles the sources, scripts, and tests into `dist/`. The npm entry point is `dist/src/index.js`, with declarations at `dist/src/index.d.ts`. Git ignores these generated directories and the local archives in `artifacts/`.

## Development

Building from source requires Node.js 24, Rust 1.92 or later, and a C/C++ toolchain. `npm run build` first downloads Microsoft's ONNX Runtime into `vendor/` and checks its SHA-256 hash; run `npm run fetch:onnxruntime` before calling Cargo directly.

```sh
npm ci
npm run build
npm run typecheck
```

## Model setup

Download the original YuNet and SFace ONNX weights from OpenCV Zoo. The [profile](profiles/yunet-sface.json) pins both SHA-256 hashes.

```sh
mkdir -p models/yunet-sface
curl -fL https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx \
  -o models/yunet-sface/face_detection_yunet_2023mar.onnx
curl -fL https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx \
  -o models/yunet-sface/face_recognition_sface_2021dec.onnx
npm run check:models
npm test
```

The weights are supplied separately from the npm packages. See the [model licenses and attribution](licenses/models/README.md) for redistribution conditions.

Run the integration tests without downloading the weights using the synthetic graphs bundled with the source tree.

```sh
FACE_ENGINE_TEST_MANIFEST=tests/fixtures/manifest.json npm test
```

## Benchmarks and local installation

`npm run --silent bench -- photos 400` runs 400 analyses at each of 1, 2, and 4 threads, using a separate process for each setting. It reports latency, throughput, and process memory usage.

Local archives package the ESM API and its declarations separately from the Linux x64 addon. The application supplies the model files. The addon loads `libonnxruntime.so.1` from its own folder. This library selects its instructions at run time, so processors without AVX, such as the Intel Celeron J3455, are supported. The same x64 archives passed offline installation and runtime tests on Ubuntu 24.04 and Debian 13.7 with Node.js 24.22.1. The addon requires `GLIBC_2.34`, and ONNX Runtime `GLIBCXX_3.4.22`. The archives also passed the runtime test on Debian 12.

Install both archives from a consuming project.

```sh
npm install --offline --ignore-scripts \
  /path/to/artifacts/jrmc-face-engine-0.1.1.tgz \
  /path/to/artifacts/jrmc-face-engine-linux-x64-gnu-0.1.1.tgz
```

The [Native packages workflow](.github/workflows/native-packages.yml) builds Linux x64 and ARM64 archives. Each job installs the archives offline in fresh Ubuntu 24.04 and Debian 13 containers, then tests detection, embedding generation, and comparison with synthetic graphs. The x64 job repeats them on an emulated processor without AVX. The `.tgz` files are available as workflow artifacts after the checks pass.

## Photo library example

The example uses these archives in a small Node.js and SQLite application for importing photos and sorting faces by person. Follow the [model setup](#model-setup) and the [example setup instructions](example/README.md) to prepare the app. Then start it from the repository root.

```sh
npm --prefix example start
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173) to use the photo library.

To override the port or data directory, set the environment variables when starting the example.

```sh
FACE_ENGINE_MANIFEST="$PWD/profiles/yunet-sface.json" \
FACE_ENGINE_DATA_DIR="$PWD/example/data" \
PORT=4175 npm --prefix example start
```
