import {openSync, readSync, closeSync, fstatSync} from "node:fs";

// Node-measured cost accounting (T04). These static counters split the two
// costs inside a tensor read — disk loading vs BF16->float representation
// conversion — so a profiler can attribute time without changing behavior.
// They are Node measurements and are NOT SAP measurements. Reset between runs.
export const readerProfile = {
  load_ms: 0,       // time in disk reads (this.read)
  convert_ms: 0,    // time in BF16->boxed-Float conversion
  load_calls: 0,
  convert_elements: 0,
};
export function resetReaderProfile() {
  readerProfile.load_ms = 0;
  readerProfile.convert_ms = 0;
  readerProfile.load_calls = 0;
  readerProfile.convert_elements = 0;
}

// Storage adapter only: BF16 decoding, row selection, and layout conversion.
// All neural-network arithmetic is performed by the ABAP classes.
export class WeightReader {
  constructor(filename, runtime, onRead = () => {}) {
    this.runtime = runtime;
    this.onRead = onRead;
    this.fd = openSync(filename, "r");
    try {
      this.size = fstatSync(this.fd).size;
      const length = Number(this.read(0, 8).readBigUInt64LE());
      if (!Number.isSafeInteger(length) || length <= 0 || length > 16 * 1024 * 1024) {
        throw new Error("Invalid safetensors header length");
      }
      this.header = JSON.parse(this.read(8, length).toString("utf8"));
      this.offset = length + 8;
      this.bytesRead = 0;
      this.maxTensorElements = 0;
    } catch (error) {
      closeSync(this.fd);
      throw error;
    }
  }

  read(position, length) {
    const t0 = performance.now();
    const buffer = Buffer.allocUnsafe(length);
    let count = 0;
    while (count < length) {
      const read = readSync(this.fd, buffer, count, length - count, position + count);
      if (!read) throw new Error("Truncated checkpoint");
      count += read;
    }
    readerProfile.load_ms += performance.now() - t0;
    readerProfile.load_calls += 1;
    return buffer;
  }

  async readTensor(name, start, rows, transpose) {
    const tensor = this.header[name];
    if (!tensor || tensor.dtype !== "BF16" || ![1, 2].includes(tensor.shape.length)) {
      throw new Error(`Unsupported or missing tensor: ${name}`);
    }
    const [height, width = 1] = tensor.shape;
    if (!Number.isInteger(start) || !Number.isInteger(rows) || start < 0 || rows < 0 || start >= height) {
      throw new Error(`Invalid row request: ${name} ${start}/${rows}`);
    }
    const count = rows === 0 ? height - start : rows;
    const [begin, end] = tensor.data_offsets;
    if (start + count > height || end - begin !== height * width * 2 || this.offset + end > this.size) {
      throw new Error(`Invalid shape or checkpoint bounds: ${name}`);
    }
    this.onRead({name, start, rows: count, elements: count * width});
    const bytes = this.read(this.offset + begin + start * width * 2, count * width * 2);
    this.bytesRead += bytes.length;
    this.maxTensorElements = Math.max(this.maxTensorElements, count * width);
    const types = this.runtime.types;
    const data = this.runtime.Classes.ZIF_LLM_TENSOR.ty_float_tab.clone();
    const shape = this.runtime.Classes.ZIF_LLM_TENSOR.ty_shape.clone();
    const scratch = new DataView(new ArrayBuffer(4));
    const append = index => {
      scratch.setUint32(0, bytes.readUInt16LE(index * 2) << 16, true);
      data.append(new types.Float().set(scratch.getFloat32(0, true)));
    };
    const tConvert = performance.now();
    if (transpose && tensor.shape.length === 2) {
      for (let column = 0; column < width; column++) {
        for (let row = 0; row < count; row++) append(row * width + column);
      }
      shape.append(new types.Integer().set(width));
      shape.append(new types.Integer().set(count));
    } else {
      for (let index = 0; index < count * width; index++) append(index);
      shape.append(new types.Integer().set(count));
      if (tensor.shape.length === 2) shape.append(new types.Integer().set(width));
    }
    readerProfile.convert_ms += performance.now() - tConvert;
    readerProfile.convert_elements += count * width;
    return this.runtime.Classes.ZCL_LLM_TENSOR.create_from_float_table({it_data: data, it_shape: shape});
  }

  close() { closeSync(this.fd); }
}
