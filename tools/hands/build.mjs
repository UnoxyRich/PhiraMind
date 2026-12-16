// Build a pinned, offline Three.js subset. No network or Node runtime at playback.
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import esbuild from "esbuild";

const root = fileURLToPath(new URL(".", import.meta.url));
const bundle = await esbuild.build({
  stdin: {
    contents: `
  export {
    Vector2, Vector3, Vector4, Matrix3, Matrix4, Euler, Quaternion, Color,
    ShaderMaterial, ShadowMaterial, MeshStandardMaterial, MeshPhysicalMaterial, MeshBasicMaterial,
    BufferGeometry, BufferAttribute, Float32BufferAttribute, PlaneGeometry,
    Shape, ShapeGeometry, ExtrudeGeometry, CylinderGeometry, SphereGeometry,
    CapsuleGeometry, BoxGeometry, RingGeometry, CircleGeometry, TorusGeometry,
    Line, LineBasicMaterial, LineSegments, Group, Object3D, Bone, SkinnedMesh,
    Skeleton, Mesh, InstancedMesh, Scene, OrthographicCamera, PerspectiveCamera,
    WebGLRenderer, DirectionalLight, HemisphereLight, AmbientLight, PointLight,
    CanvasTexture, DataTexture, Texture, SRGBColorSpace, DoubleSide, BackSide,
    FrontSide, NoBlending, AdditiveBlending, NormalBlending, PCFShadowMap,
    MathUtils, NeutralToneMapping, ACESFilmicToneMapping, NoToneMapping,
    PMREMGenerator, LinearFilter, EquirectangularReflectionMapping
  } from "three";
  export {RoundedBoxGeometry} from "three/addons/geometries/RoundedBoxGeometry.js";
  export {RoomEnvironment} from "three/addons/environments/RoomEnvironment.js";
  `,
    resolveDir: root,
  },
  bundle: true,
  format: "iife",
  globalName: "PM3",
  minify: true,
  charset: "ascii",
  platform: "browser",
  target: "es2021",
  write: false,
  legalComments: "inline",
});
const dir = root + "../../scripts/assets/";
await mkdir(dir, { recursive: true });
const license = await readFile(root + "node_modules/three/LICENSE", "utf8");
const rendered = "/*\n" + license + "*/\n" + bundle.outputFiles[0].text;
if (/<\/script/i.test(rendered)) throw Error("Invalid inline library");
const data = gzipSync(rendered, { level: 9 });
await writeFile(dir + "three.js.gz", data);
await writeFile(dir + "THREE-LICENSE.txt", license);
console.log("Saved offline runtime", data.length, "bytes");
