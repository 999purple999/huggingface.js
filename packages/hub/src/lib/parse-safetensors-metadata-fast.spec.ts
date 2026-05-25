import { assert, it, describe } from "vitest";
import { parseSafetensorsMetadata } from "./parse-safetensors-metadata";

/**
 * Unit tests for the fast sharded-header path introduced for issue #1979.
 * These use a stubbed `fetch` so they run offline and assert HTTP-level
 * behaviour (request count, Range headers, 206 enforcement).
 */
describe("parseSafetensorsMetadata (fast sharded path, mocked fetch)", () => {
	type Call = { url: string; range: string | null };

	function makeFakeShardResponses(headerJson: Record<string, unknown>) {
		const headerBytes = new TextEncoder().encode(JSON.stringify(headerJson));
		const lenBuf = new ArrayBuffer(8);
		new DataView(lenBuf).setBigUint64(0, BigInt(headerBytes.byteLength), true);
		return { headerBytes, lenBuf };
	}

	function buildIndex(filenames: string[]) {
		const weight_map: Record<string, string> = {};
		filenames.forEach((f, i) => {
			weight_map[`tensor_${i}`] = f;
		});
		return JSON.stringify({ weight_map });
	}

	function rangeOf(init: RequestInit | undefined): string | null {
		const h = init?.headers;
		if (!h) return null;
		if (h instanceof Headers) return h.get("Range");
		if (Array.isArray(h)) {
			const e = h.find(([k]) => k.toLowerCase() === "range");
			return e ? e[1] : null;
		}
		const r = (h as Record<string, string>)["Range"] ?? (h as Record<string, string>)["range"];
		return r ?? null;
	}

	/**
	 * Builds a fetch mock that serves:
	 *  - HEAD on the index file (via `file-exists` path-check) → 200
	 *  - GET on the index file → 200 with index JSON body
	 *  - GET shard with Range "bytes=0-7" → 206 with 8-byte length
	 *  - GET shard with Range "bytes=8-…" → 206 with header JSON
	 */
	function makeFetch(calls: Call[], header: Record<string, unknown>, shards: string[]) {
		const { headerBytes, lenBuf } = makeFakeShardResponses(header);
		const indexBody = buildIndex(shards);

		return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
			const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
			const range = rangeOf(init);
			calls.push({ url, range });

			// Index file requests (used by fileExists + parseShardedIndex).
			if (url.endsWith("/model.safetensors.index.json")) {
				// fileExists uses Range bytes=0-0 probe
				if (range === "bytes=0-0") {
					return new Response("{", {
						status: 206,
						headers: {
							"Content-Range": `bytes 0-0/${indexBody.length}`,
							etag: '"index-etag"',
						},
					});
				}
				return new Response(indexBody, { status: 200, headers: { etag: '"index-etag"' } });
			}

			// Shard requests (fast path) — exactly two per shard
			if (range === "bytes=0-7") {
				return new Response(lenBuf, {
					status: 206,
					headers: {
						"Content-Range": `bytes 0-7/${8 + headerBytes.byteLength + 1024}`,
					},
				});
			}
			if (range?.startsWith("bytes=8-")) {
				return new Response(headerBytes, {
					status: 206,
					headers: {
						"Content-Range": `bytes 8-${7 + headerBytes.byteLength}/${8 + headerBytes.byteLength + 1024}`,
					},
				});
			}

			// Anything else means we slipped onto the slow path.
			throw new Error(`unexpected request to ${url} (Range=${range})`);
		};
	}

	it("sharded path issues exactly 2 HTTP requests per shard (not 3)", async () => {
		const calls: Call[] = [];
		const shards = ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"];
		const header = {
			__metadata__: { format: "pt" },
			w: { dtype: "F32", shape: [10], data_offsets: [0, 40] },
		};

		const parse = await parseSafetensorsMetadata({
			repo: "fake-org/fake-model",
			path: "model.safetensors.index.json",
			revision: "main",
			fetch: makeFetch(calls, header, shards),
		});

		assert(parse.sharded);
		assert.strictEqual(Object.keys(parse.headers).length, 3);

		// Index reads + 2 reqs per shard. fileExists adds a Range bytes=0-0 probe
		// and parseShardedIndex itself adds the downloadFile probe + body fetch,
		// but every SHARD must be exactly 2.
		const shardCalls = calls.filter((c) => c.url.includes("/model-0000"));
		assert.strictEqual(shardCalls.length, 2 * shards.length, `expected ${2 * shards.length} shard reqs, got ${shardCalls.length}`);

		const ranges = shardCalls.map((c) => c.range);
		const lengthProbes = ranges.filter((r) => r === "bytes=0-7").length;
		const bodyReads = ranges.filter((r) => r?.startsWith("bytes=8-")).length;
		assert.strictEqual(lengthProbes, shards.length);
		assert.strictEqual(bodyReads, shards.length);
	});

	it("rejects a shard response that returns 200 (server ignored Range)", async () => {
		const calls: Call[] = [];
		const header = { w: { dtype: "F32", shape: [4], data_offsets: [0, 16] } };
		const headerBytes = new TextEncoder().encode(JSON.stringify(header));
		const lenBuf = new ArrayBuffer(8);
		new DataView(lenBuf).setBigUint64(0, BigInt(headerBytes.byteLength), true);

		const fakeFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
			const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
			const range = rangeOf(init);
			calls.push({ url, range });

			if (url.endsWith("/model.safetensors.index.json")) {
				if (range === "bytes=0-0") {
					return new Response("{", {
						status: 206,
						headers: { "Content-Range": "bytes 0-0/100", etag: '"e"' },
					});
				}
				return new Response(buildIndex(["model-00001-of-00001.safetensors"]), {
					status: 200,
					headers: { etag: '"e"' },
				});
			}

			// Simulate a misbehaving CDN that returns the entire shard body (200)
			// instead of honoring the Range request. We MUST refuse this.
			return new Response(new Uint8Array(1_000_000), { status: 200 });
		};

		await assert.rejects(
			parseSafetensorsMetadata({
				repo: "fake-org/fake-model",
				path: "model.safetensors.index.json",
				revision: "main",
				fetch: fakeFetch,
			}),
			/did not honor Range/,
		);
	});

	it("rejects an oversized header length", async () => {
		const calls: Call[] = [];
		const oversized = new ArrayBuffer(8);
		// 100 MB header — well above the 25 MB cap.
		new DataView(oversized).setBigUint64(0, BigInt(100 * 1024 * 1024), true);

		const fakeFetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
			const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
			const range = rangeOf(init);
			calls.push({ url, range });

			if (url.endsWith("/model.safetensors.index.json")) {
				if (range === "bytes=0-0") {
					return new Response("{", {
						status: 206,
						headers: { "Content-Range": "bytes 0-0/100", etag: '"e"' },
					});
				}
				return new Response(buildIndex(["model-00001-of-00001.safetensors"]), {
					status: 200,
					headers: { etag: '"e"' },
				});
			}
			if (range === "bytes=0-7") {
				return new Response(oversized, {
					status: 206,
					headers: { "Content-Range": "bytes 0-7/200000000" },
				});
			}
			throw new Error("should have refused after oversized header length");
		};

		await assert.rejects(
			parseSafetensorsMetadata({
				repo: "fake-org/fake-model",
				path: "model.safetensors.index.json",
				revision: "main",
				fetch: fakeFetch,
			}),
			/header is too big/,
		);
	});
});
