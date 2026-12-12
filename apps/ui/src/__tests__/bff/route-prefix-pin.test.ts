/** @jest-environment node */
/**
 * CF-97-61 (a), SE-9745-02: next-auth's own middleware returns early for any
 * pathname that starts with `/api/auth` (the NEXTAUTH_URL path), `/_next` or
 * `/favicon.ico`, so a route placed under those prefixes would be session-free.
 * The only route allowed there is the next-auth catch-all.
 *
 * Dynamic segments in the first position (or right after `api`) are refused too:
 * they could serve a path under one of those prefixes. Router roots other than
 * `src/app` must not exist (a `pages` or root-level `app` tree would add routes
 * this pin does not walk).
 *
 * `offenders` is a pure function over a list of paths relative to a router root, so
 * the planted-route cases never create files.
 *
 * Documented limits (not decidable from a file list): a path produced at run time (a
 * `NextResponse.rewrite`/`redirect` in middleware or a route handler), `next.config`
 * `rewrites`/`redirects`/`headers`/`basePath`/`i18n`/`trailingSlash` (the config has none
 * of these today; only `rewrites` is pinned, in bff-pins.test.ts), a custom `pageExtensions`, and look-alike
 * Unicode names (a different URL from the ASCII prefix, so a different matcher case).
 * Over-flagging is intended: private `_x` folders and non-URL special files under a
 * sensitive prefix are reported too.
 *
 * The interception model in `urlSegments` (`(.)`, `(..)`, `(..)(..)`, `(...)`, `%5F`
 * folders, groups, slots) was verified against Next 14.2.35. Re-check it, with a real
 * build, whenever Next is upgraded (CF-97-44).
 */
import fs from "fs";
import path from "path";

const APP = path.resolve(__dirname, "../../app");
// Exact relative paths (under the router root) that may sit under a session-free prefix. No glob,
// wildcard or directory prefix (the test below rejects them); add a path with the reason in the review.
const ALLOWED: readonly string[] = ["api/auth/[...nextauth]/route.ts"];
const isExactPath = (entry: string) => !/[*?{}]|^\/|\/$/.test(entry) && /\.[a-z]+$/.test(entry);

/**
 * The URL segments a file under `src/app` can serve, after the App Router's file-system
 * conventions (Next.js 14); see the table in the CF-97-61 r3 report:
 *  - route groups `(x)` and parallel slots `@x` are not part of the URL: dropped;
 *  - an interception marker prefixes a segment: `(.)x` same level (no pop), `(..)x` one
 *    level up (pops one URL segment), `(..)(..)x` two, `(...)x` from the root (clears
 *    the URL so far); the rest of the segment is the name;
 *  - `%5F` is how a folder starts with `_` and stays routable: segments are percent-decoded
 *    (conservatively, any encoding), so `%5Fnext` is `_next`;
 *  - the file name is the last segment (it is judged like any other: `favicon.ico`, `[x].tsx`).
 * Private `_x` folders, special files (`layout`, `error`, ...) and metadata files are NOT
 * removed here: judging them as plain segments can only over-flag, never under-flag.
 */
function urlSegments(file: string): string[] {
  const url: string[] = [];
  for (const raw of file.split("/")) {
    let seg = raw;
    try {
      seg = decodeURIComponent(raw);
    } catch {
      // keep the raw text
    }
    if (/^\((?!\.{1,3}\))[^)]*\)$/.test(seg) || seg.startsWith("@")) continue;
    for (;;) {
      const m = /^\((\.{1,3})\)/.exec(seg);
      if (!m) break;
      if (m[1] === "...") url.length = 0;
      else if (m[1] === "..") url.pop();
      seg = seg.slice(m[0].length);
    }
    if (seg !== "") url.push(seg);
  }
  return url;
}

/** Paths (relative to the router root, `/`-separated) that put a route under a session-free prefix. */
function offenders(files: string[]): string[] {
  return files.filter((file) => {
    const [first = "", second = ""] = urlSegments(file);
    const underAuth = first === "api" && second.startsWith("auth");
    const underFree = first.startsWith("favicon.ico") || first.startsWith("_next");
    // A dynamic segment (`[x]`, `[...x]`, `[[...x]]`) in the first URL position, or in the
    // second when the first is `api`, can match `/favicon.icox`, `/_nextfoo` or `/api/authx`.
    const dynamicFirst = first.startsWith("[");
    const dynamicAfterApi = first === "api" && second.startsWith("[");
    return (underAuth && !ALLOWED.includes(file)) || underFree || dynamicFirst || dynamicAfterApi;
  });
}

const RULE =
  "Files under `favicon.ico*`, `_next*` and `api/auth*` are answered without a session check " +
  "(next-auth's middleware returns early for those prefixes), and so is any route behind a " +
  "dynamic segment in the first URL position or right after `api`, and any router root other " +
  "than src/app. To add one on purpose, add it to an explicit allow-list in this test and have " +
  "that change reviewed.";

/** Throws the rule, the offending paths and what to do when `found` is not empty. */
function failIfAny(where: string, found: string[], todo: string): void {
  if (found.length === 0) return;
  throw new Error(`${RULE}\nOffending in ${where}:\n${found.map((f) => `  - ${f}`).join("\n")}\nWhat to do: ${todo}`);
}

function assertNoOffenders(where: string, files: string[]): void {
  const kind = where === "public/" ? "file" : "route";
  failIfAny(where, offenders(files), `move or rename the ${kind}, or add its exact path to \`ALLOWED\` in this test, with the reason in the review (${where}).`);
}

/** `existing` are the router-root directories that exist and must not (absolute or relative). */
function assertNoOtherRoots(existing: string[]): void {
  failIfAny("router roots", existing, "delete the directory (only src/app may hold routes), or extend this pin to walk it with the same rules.");
}

const walk = (dir: string, base = ""): string[] =>
  fs.readdirSync(path.join(dir, base), { withFileTypes: true }).flatMap((e) => {
    const rel = base ? `${base}/${e.name}` : e.name;
    return e.isDirectory() ? walk(dir, rel) : [rel];
  });

describe("no route under a prefix next-auth's middleware skips (CF-97-61)", () => {
  it("the real app tree has the next-auth catch-all and nothing else there", () => {
    const files = walk(APP);
    for (const entry of ALLOWED) expect(files).toContain(entry);
    assertNoOffenders("src/app", files);
  });

  it("ALLOWED holds exact relative paths only, each once", () => {
    expect(ALLOWED.every(isExactPath)).toBe(true);
    expect(new Set(ALLOWED).size).toBe(ALLOWED.length);
  });

  it.each(["api/auth/*", "api/**/route.ts", "api/auth/", "/api/auth/x.ts", "api/auth", "api/{a,b}.ts", "api/au?h/x.ts"])(
    "%s is not an exact path",
    (entry) => {
      expect(isExactPath(entry)).toBe(false);
    },
  );

  it("public/ holds no file whose URL is under a session-free prefix", () => {
    // Files in public/ are served at their path; the matcher also skips /favicon.ico, so a
    // public favicon.ico or a public/api/auth tree would be session-free by design.
    const publicDir = path.resolve(__dirname, "../../../public");
    assertNoOffenders("public/", fs.existsSync(publicDir) ? walk(publicDir) : []);
  });

  it("no other router root exists (src/pages, pages, app at the package root)", () => {
    const roots = ["../../pages", "../../../pages", "../../../app"].map((rel) => path.resolve(__dirname, rel));
    assertNoOtherRoots(roots.filter((dir) => fs.existsSync(dir)));
  });

  it.each([
    "[slug]/[...rest]/page.tsx",
    "[[...all]]/page.tsx",
    "[a]/route.ts",
    "(g)/[x]/[y]/page.tsx",
    "api/[name]/route.ts",
    "api/[...p]/route.ts",
    // interception markers sit in the same segment as the dynamic part (SE-9760-09)
    "(.)[slug]/page.tsx",
    "(..)[x]/page.tsx",
    "(...)[x]/page.tsx",
    "@modal/(.)[id]/page.tsx",
    "@modal/(...)[x]/page.tsx",
    "api/(.)[x]/route.ts",
    // a marker re-roots the URL: these end up under a session-free prefix
    "runs/(...)api/authx/page.tsx",
    "runs/(..)api/auth/other/route.ts",
    "a/b/(..)(..)favicon.icox/page.tsx",
    "(.)(.)[x]/page.tsx",
    // percent-encoded underscore folders are routable
    "%5Fnext/page.tsx",
    "%5fnext/x/route.ts",
    "api/%61uth/x/route.ts",
    "api/authx/route.ts",
    "api/auth-foo/page.tsx",
    "api/auth/other/route.ts",
    "api/auth/[...nextauth]/extra.ts",
    "api/auth/[...nextauth]/route.tsx",
    "api/auth/route.ts",
    "favicon.ico/route.ts",
    "favicon.icox/page.tsx",
    "favicon.ico",
    "_next/x/page.tsx",
    "_nextfoo/route.ts",
    "(group)/favicon.ico/page.tsx",
    "(a)/(b)/_next/route.ts",
  ])("a planted %s is an offender", (planted) => {
    expect(offenders([...ALLOWED, "runs/page.tsx", planted])).toEqual([planted]);
  });

  it.each([
    "api/admin/kill-switch/route.ts",
    "api/admin/runs/[id]/resume/route.ts",
    "api/admin/runs/[id]/entries-latch/clear/route.ts",
    "runs/[id]/page.tsx",
    "runs/[id]/error.tsx",
    "optimize/[id]/page.tsx",
    "bff/api/v1/[...path]/route.ts",
    "api/auth/[...nextauth]/route.ts",
    "api/v1/route.ts",
    "(g)/models/page.tsx",
    "(g)/runs/[id]/page.tsx",
    // interception markers on static segments under non-sensitive prefixes
    "(.)runs/[id]/page.tsx",
    "(..)runs/[id]/page.tsx",
    "(..)(..)x/page.tsx",
    "@modal/(.)runs/[id]/page.tsx",
    "runs/(...)optimize/[id]/page.tsx",
    "api/admin/(.)runs/[id]/route.ts",
    // private folders, special files and metadata files that cannot serve a sensitive URL
    "_components/button.tsx",
    "%5Fother/page.tsx",
    "runs/layout.tsx",
    "runs/[id]/loading.tsx",
    "not-found.tsx",
    "global-error.tsx",
    "icon.png",
    "opengraph-image.tsx",
    "sitemap.ts",
    "robots.txt",
    "page.tsx",
  ])(
    "%s is not an offender",
    (ok) => {
      expect(offenders([ok])).toEqual([]);
    },
  );
});

describe("the failure messages tell a developer what to do (CR-6061-01, SE-9760-15)", () => {
  const message = (fn: () => void): string => {
    try {
      fn();
    } catch (e) {
      return (e as Error).message;
    }
    return "";
  };

  it("an app-tree offender: the rule, the path and the allow-list guidance", () => {
    const m = message(() => assertNoOffenders("src/app", [...ALLOWED, "favicon.ico", "runs/page.tsx", "api/authx/route.ts"]));
    expect(m).toContain("Files under `favicon.ico*`, `_next*` and `api/auth*` are answered without a session check");
    expect(m).toContain("next-auth's middleware returns early for those prefixes");
    expect(m).toContain("Offending in src/app:\n  - favicon.ico\n  - api/authx/route.ts");
    expect(m).not.toContain("runs/page.tsx");
    expect(m).toContain("explicit allow-list in this test and have that change reviewed");
  });

  it("a router root: names the directory and says to delete it", () => {
    const m = message(() => assertNoOtherRoots(["/x/apps/ui/src/pages", "/x/apps/ui/app"]));
    expect(m).toContain("any router root other than src/app");
    expect(m).toContain("Offending in router roots:\n  - /x/apps/ui/src/pages\n  - /x/apps/ui/app");
    expect(m).toContain("What to do: delete the directory");
  });

  it("a public-tree offender: names the file and the tree", () => {
    const m = message(() => assertNoOffenders("public/", ["favicon.ico", "logo.png"]));
    expect(m).toContain("Offending in public/:\n  - favicon.ico");
    expect(m).not.toContain("logo.png");
    expect(m).toContain("(public/)");
  });

  it("the message names the kind of node and where to add an exception", () => {
    const publicMsg = message(() => assertNoOffenders("public/", ["favicon.ico"]));
    expect(publicMsg).toContain("move or rename the file, or add its exact path to `ALLOWED` in this test, with the reason in the review");
    const appMsg = message(() => assertNoOffenders("src/app", ["api/authx/route.ts"]));
    expect(appMsg).toContain("move or rename the route, or add its exact path to `ALLOWED`");
  });

  it("nothing offending: no error", () => {
    expect(message(() => assertNoOffenders("src/app", [...ALLOWED, "runs/[id]/page.tsx"]))).toBe("");
    expect(message(() => assertNoOtherRoots([]))).toBe("");
  });
});
