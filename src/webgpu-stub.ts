// Browser builds never execute this module. Node loads the real `webgpu` package instead.
export const globals = {};
export function create(): never {
    throw new Error("The Node WebGPU package is not available in the browser.");
}
