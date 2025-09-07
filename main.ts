import { Elysia, t } from "elysia";
import { PGlite } from "@electric-sql/pglite";
import { vector } from "@electric-sql/pglite/vector";
import * as ort from "onnxruntime-web/webgpu";
ort.env.wasm.wasmPaths = new URL(
  "node_modules/@huggingface/transformers/dist/",
  import.meta.url,
).href;
globalThis[Symbol.for("onnxruntime")] = ort;
const {
  env,
  pipeline,
} = await import(
  "./node_modules/@huggingface/transformers/dist/transformers.web.js"
);

env.localModelPath =
  new URL("/Users/teo/vectorbase/models/", import.meta.url).href;
env.allowLocalModels = true;

const db = new PGlite({
  extensions: { vector },
});

const extractor = await pipeline(
  "feature-extraction",
  "Xenova/all-MiniLM-L6-v2",
  { device: "wasm" },
);

console.log(
  await db.exec(`
  CREATE TABLE IF NOT EXISTS todo (
    id SERIAL PRIMARY KEY,
    task TEXT,
    done BOOLEAN DEFAULT false
  );
  INSERT INTO todo (task, done) VALUES ('Install PGlite from NPM', true);
  INSERT INTO todo (task, done) VALUES ('Load PGlite', true);
  INSERT INTO todo (task, done) VALUES ('Create a table', true);
  INSERT INTO todo (task, done) VALUES ('Insert some data', true);
  INSERT INTO todo (task) VALUES ('Update a task');
`),
);

const app = new Elysia()
  .get("/", "Hello Elysia")
  .get(
    "/todo/:id",
    async ({ params: { id } }) =>
      await db.query("SELECT * from todo WHERE id = $1", [id]),
  )
  .post(
    "/embed",
    async ({ body }) =>
      JSON.stringify(
        await extractor(body.sentence, { pooling: "mean", normalize: true }),
      ),
    {
      body: t.Object({
        sentence: t.String(),
      }),
    },
  );

Deno.serve(app.fetch);
