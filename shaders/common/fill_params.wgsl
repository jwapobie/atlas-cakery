// Params shared by fill_init and fill_step (manifest paramSets.fill).

struct FillParams {
    size: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    cell: f32,
    eps_slope: f32,
    big: f32,
    reserved3: f32,
};

@group(0) @binding(0) var<uniform> P: FillParams;
