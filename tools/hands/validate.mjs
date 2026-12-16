// Validate standalone skins and animations as binary glTF, independently
// of the local subset reader. UVs on the blank screen are used by Blender.
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import validator from "gltf-validator";

const paths = process.argv.slice(2);
if (!paths.length) throw Error("Provide at least one GLB");
for (const path of paths) {
  const { issues } = await validator.validateBytes(readFileSync(path), { uri: basename(path) });
  console.log(basename(path), issues.numErrors, "errors,", issues.numWarnings, "warnings");
  if (issues.numErrors || issues.numWarnings) {
    console.error(issues.messages.filter((m) => m.severity < 2).slice(0, 5));
    process.exitCode = 1;
  }
}
