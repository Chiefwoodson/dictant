// Inference for 24×24 cells with the scanner's four geometry features.
// Buffers are private to the classifier. Call logits synchronously per cell.
function createDictantCNN(model) {
  function decode(s, Type) {
    const data = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    return new Type(data.buffer);
  }

  function unpack(layer, inputs) {
    const bias = decode(layer.bias, Float32Array);
    const scales = decode(layer.scales, Float32Array);
    const weights = Float32Array.from(decode(layer.weights, Int8Array));
    if (weights.length !== inputs * layer.out || bias.length !== layer.out || scales.length !== layer.out) {
      throw new Error('Неверные размеры весов CNN');
    }
    for (let i = 0; i < weights.length; i++) weights[i] *= scales[Math.floor(i / inputs)];
    return { weights, bias };
  }

  function convolution(layer, side, channels) {
    const {weights, bias} = unpack(layer, channels * 9);
    const width = side + 2;
    const plane = width * width;
    const padded = new Float32Array(plane * channels);
    const outSide = layer.pool ? side / 2 : side;
    const output = new Float32Array(layer.out * outSide * outSide);
    const sums = new Float32Array(side * side);
    return input => {
      for (let c = 0; c < channels; c++) {
        for (let y = 0; y < side; y++) {
          const start = (c * side + y) * side;
          padded.set(input.subarray(start, start + side), c * plane + (y + 1) * width + 1);
        }
      }
      let dst = 0, k = 0;
      for (let o = 0; o < layer.out; o++) {
        sums.fill(bias[o]);
        for (let c = 0; c < channels; c++) {
          const a = weights[k++], b = weights[k++], d = weights[k++];
          const e = weights[k++], f = weights[k++], g = weights[k++];
          const h = weights[k++], i = weights[k++], j = weights[k++];
          let pos = 0;
          for (let y = 0; y < side; y++) {
            let p = c * plane + y * width;
            for (let x = 0; x < side; x++, p++) {
              sums[pos++] += padded[p]*a + padded[p+1]*b + padded[p+2]*d +
                padded[p+width]*e + padded[p+width+1]*f + padded[p+width+2]*g +
                padded[p+2*width]*h + padded[p+2*width+1]*i + padded[p+2*width+2]*j;
            }
          }
        }
        if (layer.pool) {
          for (let y = 0; y < side; y += 2) {
            for (let x = 0; x < side; x += 2) {
              const p = y * side + x;
              output[dst++] = Math.max(0, sums[p], sums[p+1], sums[p+side], sums[p+side+1]);
            }
          }
        } else {
          for (const value of sums) output[dst++] = Math.max(0, value);
        }
      }
      return output;
    };
  }

  function dense(layer, inputs, relu) {
    const {weights, bias} = unpack(layer, inputs);
    return input => {
      const out = new Float32Array(layer.out);
      for (let row = 0, offset = 0; row < layer.out; row++) {
        let total = bias[row];
        for (let j = 0; j < inputs; j++) total += input[j]*weights[offset++];
        out[row] = relu ? Math.max(0, total) : total;
      }
      return out;
    };
  }

  if (model.format !== 1 || model.dense[1].out !== model.classes.length) throw new Error('Неверная версия CNN');
  let side = 24, channels = 1;
  const blocks = model.blocks.map(layer => {
    const op = convolution(layer, side, channels);
    if (layer.pool) side /= 2;
    channels = layer.out;
    return op;
  });
  const features = new Float32Array(channels * side * side + 4);
  const hidden = dense(model.dense[0], features.length, true);
  const scores = dense(model.dense[1], model.dense[0].out, false);
  function logits(x) {
    if (x.length !== 580) throw new Error('Ожидаются 580 признаков клетки');
    let z = x;
    for (const block of blocks) z = block(z);
    features.set(z);
    for (let j = 0; j < 4; j++) features[z.length+j] = 5 * (x[576+j] - .5);
    return scores(hidden(features));
  }
  return {logits, classes: model.classes};
}
if (typeof module !== 'undefined' && module.exports) module.exports = createDictantCNN;
