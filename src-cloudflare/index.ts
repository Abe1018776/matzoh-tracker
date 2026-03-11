/**
 * Matzoh Tracker Cloudflare Worker
 * Proxies frame images to Roboflow API for inference, hiding the API key.
 */

const ROBOFLOW_API_KEY = "et77e5WN236DcwxlGxBN";
const ROBOFLOW_MODEL_ID = "new-object-detection-dataset-2026/8";

export default {
  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);

    // API: detect objects in a frame
    if (url.pathname === "/api/detect" && request.method === "POST") {
      return handleDetect(request);
    }

    // Everything else falls through to static assets (served by wrangler assets)
    return new Response("Not found", { status: 404 });
  },
} satisfies ExportedHandler;

async function handleDetect(request: Request): Promise<Response> {
  try {
    const body = await request.json() as { image: string };
    if (!body.image) {
      return Response.json({ error: "No image provided" }, { status: 400 });
    }

    // body.image is base64-encoded JPEG (without data URI prefix)
    const confidence = 25;
    const overlap = 45;

    const roboflowUrl = `https://detect.roboflow.com/${ROBOFLOW_MODEL_ID}?api_key=${ROBOFLOW_API_KEY}&confidence=${confidence}&overlap=${overlap}`;

    const resp = await fetch(roboflowUrl, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: body.image,
    });

    if (!resp.ok) {
      const text = await resp.text();
      return Response.json(
        { error: `Roboflow API error: ${resp.status}`, detail: text },
        { status: 502 }
      );
    }

    const result = await resp.json();
    return Response.json(result, {
      headers: { "Access-Control-Allow-Origin": "*" },
    });
  } catch (e: any) {
    return Response.json({ error: e.message }, { status: 500 });
  }
}
