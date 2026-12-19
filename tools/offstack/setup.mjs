import {execFileSync} from "node:child_process";
import {existsSync, mkdirSync} from "node:fs";
import {fileURLToPath} from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const target = fileURLToPath(new URL("../../.deps/open-abap-core", import.meta.url));
const revision = "239b817e6fd05e62854fed25663f002c60dda07c";
const git = (...args) => execFileSync("git", args, {cwd: root, encoding: "utf8"});

if (existsSync(target)) {
  const actual = git("-C", target, "rev-parse", "HEAD").trim();
  if (actual !== revision || git("-C", target, "status", "--porcelain").trim()) {
    throw new Error(`Expected an unmodified open-abap-core at ${revision} in ${target}`);
  }
} else {
  mkdirSync(new URL("../../.deps/", import.meta.url), {recursive: true});
  execFileSync("git", ["clone", "--no-checkout", "https://github.com/open-abap/open-abap-core.git", target], {stdio: "inherit"});
  git("-C", target, "checkout", "--detach", revision);
}
console.log(`open-abap-core: ${revision}`);
