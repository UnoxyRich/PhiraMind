// Use exactly the browser's rig and solver for export and geometric checks.
// No package install is needed to load the committed, pinned runtime.
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { runInThisContext } from "node:vm";

const src = new URL("../../scripts/", import.meta.url);
const read = (filename) => readFileSync(new URL(filename, src));
globalThis.window = globalThis;
globalThis.HandKernel = read("../phiramind/models/hand.wasm").toString("base64");
runInThisContext(gunzipSync(read("assets/three.js.gz")).toString(), { filename: "three.js" });
for (const name of ["contacts", "hand_model", "hand_motion"]) {
  runInThisContext(read("web/" + name + ".js").toString(), { filename: name + ".js" });
}
export const T = globalThis.PM3;
export const file = read("assets/hand.glb");
export const hand = HandModel.decode(file);
export const compile = (record) => HandMotion.compile(record.replay, hand.rig);
