// Same math as the Python pipeline's eBay-calibrated model (src/ebay_model.py), using the coefficients that
// src/export_web_model.py writes to model.json. Shared by the web page and the Node check script.

export const RAM_TYPES = ["DDR3", "DDR4", "DDR5", "unknown"];
export const STORAGE_TYPES = ["NVMe SSD", "SATA SSD", "SSD", "HDD"];

/**
 * @param model  parsed model.json
 * @param pc     {cpuScore, gpuScore, ramGB, ramType, storageGB, storageType, prebuilt}
 * @returns      {price, parts: {cpu, gpu, ram, storage}, partsSum}
 */
export function estimate(model, pc) {
  const p = model.parts;
  const cpu = Math.exp(p.cpu.a + p.cpu.b * Math.log(pc.cpuScore));
  const gpu = Math.exp(p.gpu.a + p.gpu.b * pc.gpuScore);
  const ram = Math.exp(p.ram.a[pc.ramType] + p.ram.b * Math.log(pc.ramGB));
  const hdd = pc.storageType === "HDD";
  // The pipeline prices hard drives at 0: a used HDD adds little to a PC's price
  const storage = hdd ? 0 : Math.exp(p.ssd.a[pc.storageType] + p.ssd.b * Math.log(pc.storageGB));
  const partsSum = cpu + gpu + ram + storage;

  const floor = (v) => Math.log(Math.max(v, p.floor));
  const x = {
    log_cpu: floor(cpu), log_gpu: floor(gpu), log_ram: floor(ram), log_ssd: floor(storage),
    prebuilt: pc.prebuilt ? 1 : 0, hdd: hdd ? 1 : 0, ebay: 1,
    ebay_x_log_parts_sum: Math.log(Math.max(partsSum, p.parts_sum_floor)),
  };
  const m = model.pooled;
  let logPrice = m.intercept;
  m.features.forEach((f, i) => { logPrice += m.coef[i] * (x[f] - m.mean[i]) / m.scale[i]; });
  return { price: Math.exp(logPrice), parts: { cpu, gpu, ram, storage }, partsSum };
}

const norm = (s) => s.toLowerCase().replace(/\b(amd|intel|nvidia|geforce|radeon|core|processor)\b/g, "")
  .replace(/[^a-z0-9]/g, "");

/** Finds a CPU/GPU in the model list by name: exact first, then a unique normalized match. */
export function findModel(list, query) {
  const q = query.trim().toLowerCase();
  if (!q) return null;
  const exact = list.find((m) => m.name.toLowerCase() === q);
  if (exact) return exact;
  const nq = norm(q);
  if (!nq) return null;
  const same = list.filter((m) => norm(m.name) === nq);
  if (same.length === 1) return same[0];
  const partial = list.filter((m) => norm(m.name).includes(nq));
  if (partial.length === 1) return partial[0];
  // "5600x" matches both 5600X and 5600X3D; the name that ends with it is the one meant
  const suffix = partial.filter((m) => norm(m.name).endsWith(nq));
  return suffix.length === 1 ? suffix[0] : null;
}
