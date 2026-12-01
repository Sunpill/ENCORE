// PROBE COPY (parallel_setup_0925): memory probe + batch client added, crypto untouched.
// SECOND COPY (baseline_x3_0927): preclient role added (keys generated ahead of the query), crypto untouched.
// Public deterministic PackParams cache derivative; fresh keys and crypto kernels unchanged.
// Derived from reviewed upstream src/bin/inspire.rs SHA256 be58237d578862d0dc4f97d93d258f94c457f774c7062f5bb51bfc73a293b6bd
use inspire::packing::ToStr;

use clap::Parser;
use inspire::packing::PackingType;
use inspire::scheme::ProtocolType;

use log::debug;
use rand::{thread_rng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use spiral_rs::arith::multiply_uint_mod;
use spiral_rs::arith;

use spiral_rs::aligned_memory::AlignedMemory64;
use spiral_rs::{
    client::*,
    params::*,
    poly::*,
    gadget::*,
};

use spiral_rs::poly::{PolyMatrix, PolyMatrixRaw, PolyMatrixNTT};
use spiral_rs::number_theory::invert_uint_mod;

use inspire::{bits::*, client::*, kernel::*, measurement::*, modulus_switch::*, packing::*, params::*, scheme::*, server::*};

use inspire::interpolate::*;

use std::{marker::PhantomData, time::Instant};
use std::collections::HashMap;

pub const RGSW_SEEDS: [[u8; 32]; 6] = [
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,],
];

pub trait RGSWPIR<'a> {
    fn new_rgswpir<'b>(
        params: &'a Params,
        db: &[u16],
        interpolate_degree: usize,
    ) -> Self;

    fn perform_online_computation_simplepir_and_rgsw(
        &self,
        gamma: usize,
        first_dim_queries_packed: &[u64],
        ct_gsw: PolyMatrixNTT<'a>,
        offline_vals: &OfflinePrecomputedValues<'a>,
        packing_keys: &mut PackingKeys<'a>,
        measurement: Option<&mut Measurement>,
    ) -> Vec<Vec<u8>>;
    
}

impl<'a, T: Sync> RGSWPIR<'a> for YServer<'a, T> where
T: Sized + Copy + ToU64 + Default + std::marker::Sync,
*const T: ToM512,
u64: From<T>,
{
    fn new_rgswpir<'b>(
        params: &'a Params,
        db: &[u16],
        interpolate_degree: usize,
    ) -> Self {
        let second_level_packing_mask = PackingType::InspiRING;
        let bytes_per_pt_el = std::mem::size_of::<u16>();
        debug!("bytes_per_pt_el: {}", bytes_per_pt_el);

        let poly_len = params.poly_len;

        let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
        let db_cols = params.instances * params.poly_len;

        let sz_bytes = db_rows * db_cols * bytes_per_pt_el;

        let gamma = poly_len;
        let db_cols_prime = db_cols / gamma;
        let c = db_cols_prime / interpolate_degree;

        let mut db_buf_aligned = AlignedMemory64::new(sz_bytes / 8);
        let db_buf_mut = as_bytes_mut(&mut db_buf_aligned);
        let db_buf_ptr = db_buf_mut.as_mut_ptr() as *mut u16;

        let can_use_pt_ntt = params.pt_modulus % (2*poly_len as u64) == 1;

        let mod_str = format!("[{}]", params.pt_modulus);
        let plaintext_params = if can_use_pt_ntt {
            internal_params_for(poly_len, 0, 0, 1, 28, 3, &mod_str)
        } else {
            let modulus = params.pt_modulus;
            let moduli = [params.pt_modulus; 4];
            let modulus_log2 = arith::log2_ceil(modulus);
            let (barrett_cr_0, barrett_cr_1) = arith::get_barrett(&moduli);
            let (barrett_cr_0_modulus, barrett_cr_1_modulus) = arith::get_barrett_crs(modulus);
            Params {
                poly_len: poly_len,
                poly_len_log2: params.poly_len_log2,
                ntt_tables: Vec::new(),
                scratch: Vec::new(),
                crt_count: 1,
                barrett_cr_0: barrett_cr_0,
                barrett_cr_1: barrett_cr_1,
                barrett_cr_0_modulus: barrett_cr_0_modulus,
                barrett_cr_1_modulus: barrett_cr_1_modulus,
                mod0_inv_mod1: 0,
                mod1_inv_mod0: 0,
                moduli: moduli,
                modulus: params.pt_modulus,
                modulus_log2: modulus_log2 ,
                noise_width: 0.,
                n: 0,
                pt_modulus: 0,
                q2_bits: 0,
                t_conv: 0,
                t_exp_left: 0,
                t_exp_right: 0,
                t_gsw: 0,
                expand_queries: false,
                db_dim_1: 0,
                db_dim_2: 0,
                instances: 0,
                db_item_size: 0,
                version: 0
            }
        };


        let mut monomials = Vec::with_capacity(2*poly_len);

        if can_use_pt_ntt {
            for i in 0..poly_len {
                let mut monomial = PolyMatrixRaw::zero(&plaintext_params, 1, 1);
                monomial.get_poly_mut(0, 0)[i] = 1;
                monomials.push(monomial.ntt());
            }
            for i in 0..poly_len {
                monomials.push(-&monomials[i]);
            }
        }

        let num_inv = invert_uint_mod(interpolate_degree as u64, plaintext_params.modulus).unwrap();

        let step = db_rows / 8;
        for i in 0..db_rows {
            if i % step == 0 {
                print!("i={} -> ",i);
            }

            for which_poly in 0..c {

                let mut points = Vec::new();
    
                for j_prime in 0..interpolate_degree {
                    let mut point = PolyMatrixRaw::zero(&plaintext_params, 1, 1);
                    for k in 0..gamma {
                        let j = which_poly * interpolate_degree * gamma + j_prime * gamma + k;
                        let idx = j * db_rows + i;
                        point.get_poly_mut(0, 0)[k] = db[idx] as u64;
                    }
                    points.push(point);
                }
                let coeffs = if can_use_pt_ntt {
                    cooley_tukey(
                        &plaintext_params,
                        points.iter().map(|x| x.ntt()).collect::<Vec<_>>(),
                        monomials.as_slice()).iter().map(|x| x.raw()).collect::<Vec<_>>()
                } else {
                    cooley_tukey_without_ntt(&plaintext_params, points)
                } ;
    
                for j_prime in 0..interpolate_degree {
                    let raw_coeff = &coeffs[j_prime];
                    let temp = raw_coeff.get_poly(0, 0);
                    for k in 0..gamma {
                        let j = which_poly * interpolate_degree * gamma + j_prime * gamma + k;
                        let idx = j * db_rows + i;
                        
                        unsafe {
                            *db_buf_ptr.add(idx) = multiply_uint_mod(temp[k] as u64, num_inv, plaintext_params.modulus) as u16;
                        }
                        
                    }
                }

            }

        }

        // Parameters for the second round (the "DoublePIR" round)
        let smaller_params = params.clone();

        let mut packing_params_set: HashMap<usize, PackParams> = HashMap::new(); 
        let mut half_packing_params_set: HashMap<usize, PackParams> = HashMap::new(); 
        for gamma in vec![poly_len] {
            if !packing_params_set.contains_key(&gamma) {
                let packing_params = PackParams::new(&params, gamma);
                let half_packing_params = PackParams::new(&params, gamma >> 1);
                packing_params_set.insert(gamma, packing_params);
                half_packing_params_set.insert(gamma, half_packing_params);
            }

        }

        Self {
            params,
            packing_params_set: packing_params_set,
            half_packing_params_set: half_packing_params_set,
            smaller_params,
            db_buf_aligned,
            phantom: PhantomData,
            protocol_type: ProtocolType::SimplePIR,
            second_level_packing_mask,
            second_level_packing_body:PackingType::NoPacking,
        }
    }

    /// Perform SimplePIR-style YPIR
    fn perform_online_computation_simplepir_and_rgsw(
        &self,
        interpolate_degree: usize,
        first_dim_queries_packed: &[u64],
        ct_gsw_body: PolyMatrixNTT<'a>,
        offline_vals: &OfflinePrecomputedValues<'a>,
        packing_keys: &mut PackingKeys<'a>,
        measurement: Option<&mut Measurement>,
    ) -> Vec<Vec<u8>> {
        assert_eq!(self.protocol_type, ProtocolType::SimplePIR);

        let params = self.params;
        let gamma = params.poly_len;

        // RLWE reduced moduli
        let rlwe_q_prime_1 = params.get_q_prime_1();
        let rlwe_q_prime_2 = params.get_q_prime_2();

        let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
        let db_cols = params.instances * params.poly_len;
        let db_cols_prime = (db_cols as f64 / gamma as f64).ceil() as usize;

        assert_eq!(first_dim_queries_packed.len(), db_rows);

        // Begin online computation

        let first_pass = Instant::now();
        debug!("Performing mul...");
        let mut intermediate = AlignedMemory64::new(db_cols);
        fast_batched_dot_product_generic::<T>(
            &params,
            intermediate.as_mut_slice(),
            first_dim_queries_packed,
            db_rows,
            self.db(),
            db_rows,
            db_cols,
        );
        debug!("Done w mul...");

        let first_pass_time_us = first_pass.elapsed().as_micros();

        let mut packing_key_rotations_time_us = 0;
        let ring_packing = Instant::now();

        let packed = match self.second_level_packing_mask {
            PackingType::InspiRING => {
                let precomp_inspir_vec = &offline_vals.precomp_inspir_vec;
                let packing_key_rotations_time = Instant::now();
                packing_keys.expand();
                packing_key_rotations_time_us = packing_key_rotations_time.elapsed().as_micros();
                pack_many_lwes_inspir(
                    &self.packing_params_set[&gamma],
                    &precomp_inspir_vec,
                    intermediate.as_slice(),
                    &packing_keys,
                    gamma,
                )                
            },
            PackingType::CDKS => {
                let y_constants = &offline_vals.y_constants;
                let precomp = &offline_vals.precomp;
                pack_many_lwes(
                    &params,
                    &precomp,
                    intermediate.as_slice(),
                    db_cols_prime,
                    &packing_keys.pack_pub_params_row_1s,
                    &y_constants,
                )
            },
            PackingType::NoPacking => {
                panic!("Shouldn't be here!");
            },
        };

        let total_ring_packing_time_us = ring_packing.elapsed().as_micros();

        let rgsw_time = Instant::now();


        let mut ct_gsw = ct_gsw_body.pad_top(1);

        for i in 0..ct_gsw.cols {
            let a = PolyMatrixRaw::random_rng(params, 1, 1, &mut ChaCha20Rng::from_seed(RGSW_SEEDS[i]));
            ct_gsw.copy_into(&(-&a).ntt(), 0, i);
        }

        let ell = ct_gsw.cols / 2;
        let mut ginv_c = PolyMatrixRaw::zero(&params, 2 * ell, 1);
        let mut ginv_c_ntt = PolyMatrixNTT::zero(&params, 2 * ell, 1);
        
        let mut results = Vec::new();

        assert_eq!(db_cols_prime, packed.len());
        assert!(db_cols_prime % interpolate_degree == 0);
        let c = db_cols_prime / interpolate_degree;

        for which_poly in 0..c {
            let mut sum = PolyMatrixRaw::zero(&params, 2, 1);
            for i in (0..interpolate_degree).rev() {
                let mut prod = PolyMatrixNTT::zero(&params, 2, 1);
                gadget_invert(&mut ginv_c, &sum);
                to_ntt(&mut ginv_c_ntt, &ginv_c);
                multiply(
                    &mut prod,
                    &ct_gsw,
                    &ginv_c_ntt,
                );
                sum = &prod.raw() + &packed[which_poly * interpolate_degree + i];
                sum.reduce_mod(params.modulus);
            }
            results.push(sum);
        }
        
        let total_rgsw_time_us = rgsw_time.elapsed().as_micros();
        debug!("RGSW Time: {} us", total_rgsw_time_us);

        debug!("Packed...");
        if let Some(m) = measurement {
            m.online.first_pass_time_us = first_pass_time_us as usize;
            m.online.packing_key_rotations_time_us = packing_key_rotations_time_us as usize;
            m.online.first_pack_time_us = total_ring_packing_time_us as usize;
            m.online.rgsw_time_us = total_rgsw_time_us as usize;
        }

        let mut packed_mod_switched = Vec::with_capacity(results.len());
        for ct in results.iter() {
            let res_switched = ct.switch_and_keep(rlwe_q_prime_1, rlwe_q_prime_2, gamma);
            packed_mod_switched.push(res_switched);
        }

        packed_mod_switched

    }
}

pub fn serialize_everything(
    params: &Params,
    packing_keys: &mut PackingKeys<'_>,
    packed_query_row: AlignedMemory64,
    ct_gsw_body: PolyMatrixNTT<'_>,
) -> (Vec<u8>, usize) {
    let mut all_u64 = Vec::new();
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    for i in 0..params.t_exp_left {
        for k in 0..params.poly_len {
            all_u64.push(packing_keys.y_body_condensed.as_ref().unwrap().get_poly(0, i)[k]);
            all_u64.push(packing_keys.z_body_condensed.as_ref().unwrap().get_poly(0, i)[k]);
        }
    }
    let actual_serialized_key_bytes = all_u64.len() * std::mem::size_of::<u64>();
    for i in 0..db_rows {
        all_u64.push(packed_query_row[i]);
    }
    // let ct_gsw_body_raw = ct_gsw_body.raw();
    for i in 0..2*params.t_gsw {
        let poly = ct_gsw_body.get_poly(0, i);
        for k in 0..2*params.poly_len {
            all_u64.push(poly[k]);
        }
    }
    (all_u64.iter().flat_map(|&n| n.to_ne_bytes()).collect(), actual_serialized_key_bytes)
}

pub fn deserialize_everything<'a>(
    params: &'a Params,
    all_u8: Vec<u8>,
    public_packing_params: &PackParams<'a>,
) -> (PackingKeys<'a>, AlignedMemory64, PolyMatrixNTT<'a>) {

    let all_u64: Vec<_> = all_u8.as_slice()
     .chunks_exact(8)
     .map(|chunk| u64::from_ne_bytes(chunk.try_into().unwrap()))
     .collect();
    

    let mut cnt = 0; 
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    assert_eq!(public_packing_params.num_to_pack, params.poly_len);
    assert!(std::ptr::eq(public_packing_params.params, params));
    let packing_params = public_packing_params.clone();

    let mut y_body_condensed = PolyMatrixNTT::zero(&params, 1, params.t_exp_left);
    let mut z_body_condensed = PolyMatrixNTT::zero(&params, 1, params.t_exp_left);

    for i in 0..params.t_exp_left {
        for k in 0..params.poly_len {
            y_body_condensed.get_poly_mut(0, i)[k] = all_u64[cnt];
            cnt += 1;
            z_body_condensed.get_poly_mut(0, i)[k] = all_u64[cnt];
            cnt += 1;
        }
    }

    let packing_keys = PackingKeys {
        packing_type: PackingType::InspiRING,
        packing_params: Some(packing_params),
        full_key: true,
        y_body: Some(y_body_condensed.clone()),
        z_body: Some(z_body_condensed.clone()),
        y_body_condensed: Some(y_body_condensed),
        z_body_condensed: Some(z_body_condensed),
        expanded: false,
        y_all_condensed: None,
        y_bar_all_condensed: None,
        params: None,
        pack_pub_params_row_1s: vec![],
        fake_pack_pub_params: vec![],
    };
    let mut packed_query_row = AlignedMemory64::new(db_rows);
    packed_query_row
        .as_mut_slice()
        .copy_from_slice(&all_u64[cnt..cnt+db_rows]);

    cnt += db_rows;

    let mut ct_gsw_body_raw = PolyMatrixNTT::zero(&params, 1, 2*params.t_gsw); // before_gsw.clone();
    for i in 0..2*params.t_gsw {
        let poly = ct_gsw_body_raw.get_poly_mut(0, i);
        for k in 0..2*params.poly_len {
            poly[k] = all_u64[cnt];
            cnt += 1;
        }
    }
    (packing_keys, packed_query_row, ct_gsw_body_raw)
}



// COURIER isolated correctness harness: injective byte encoding, not a new scheme.
struct RecordGate {
    records: Vec<u8>,
    record_bytes: usize,
    targets: Vec<usize>,
    input_path: String,
    parity_path: String,
    recovered_path: String,
    warmup_trials: usize,
}

fn encode_record_15(bytes: &[u8]) -> Vec<u16> {
    let mut limbs = Vec::with_capacity((bytes.len() * 8 + 14) / 15);
    let mut accumulator = 0u32;
    let mut bits = 0usize;
    for &byte in bytes {
        accumulator |= (byte as u32) << bits;
        bits += 8;
        if bits >= 15 {
            limbs.push((accumulator & 0x7fff) as u16);
            accumulator >>= 15;
            bits -= 15;
        }
    }
    if bits != 0 { limbs.push(accumulator as u16); }
    assert_eq!(limbs.len(), (bytes.len() * 8 + 14) / 15);
    limbs
}

fn decode_record_15(limbs: &[u64], byte_len: usize) -> Vec<u8> {
    assert_eq!(limbs.len(), (byte_len * 8 + 14) / 15);
    let mut bytes = Vec::with_capacity(limbs.len() * 15 / 8);
    let mut accumulator = 0u32;
    let mut bits = 0usize;
    for &limb in limbs {
        assert!(limb < (1 << 15), "Decoded limb outside injective 15-bit domain");
        accumulator |= (limb as u32) << bits;
        bits += 15;
        while bits >= 8 {
            bytes.push((accumulator & 0xff) as u8);
            accumulator >>= 8;
            bits -= 8;
        }
    }
    assert!(bytes.len() >= byte_len);
    assert!(bytes[byte_len..].iter().all(|&v| v == 0));
    assert_eq!(accumulator, 0, "Noncanonical padding bits");
    bytes.truncate(byte_len);
    bytes
}

fn record_codec_selftest() {
    // Exercises 0xffff, every byte value, and limb/byte boundary remainders.
    for len in [0usize, 1, 2, 3, 14, 15, 16, 31, 256, 2048, 137484] {
        for pattern in 0..3 {
            let bytes: Vec<u8> = (0..len).map(|i| match pattern {
                0 => 0xff, 1 => 0, _ => (i % 256) as u8,
            }).collect();
            let limbs: Vec<u64> = encode_record_15(&bytes).iter().map(|&v| v as u64).collect();
            assert_eq!(decode_record_15(&limbs, len), bytes);
        }
    }
}

fn max_interpolate_degree(modulus: f64, d0: f64, p: f64, t_exp: f64, t_rgsw: f64, poly_len: f64) -> usize {
    // let sigma_x = 16.042421 as f64;
    let sigma_x = 6.4 as f64;
    let modulus_len = modulus.log2();
    let z1 = (2.0 as f64).powi((modulus_len / t_exp).ceil() as i32);
    let z2 = (2.0 as f64).powi((modulus_len / t_rgsw).ceil() as i32);
    let term1_variance = d0 * p.powi(2) * sigma_x.powi(2);
    let term2_variance = t_exp * poly_len.powi(2) * z1.powi(2) * sigma_x.powi(2) / 4.0;
    let term3_variance = t_rgsw * poly_len * z2.powi(2) * sigma_x.powi(2) / 2.0;

    debug!("d0 = {}", d0);
    debug!("-- term1 std: {}", term1_variance.log2()/2.);
    debug!("-- term2 std: {}", term2_variance.log2()/2.);
    debug!("-- term3 std: {}", term3_variance.log2()/2.);
    
    let total_log2_std_before_poly_eval = (term1_variance + term2_variance + term3_variance).sqrt().log2();
    // let error_rate = 31.0 * (2 as f64).ln();

    let log2_std_upper_bound = (modulus / (2.*2.*p)).log2() - (2.0 * 41.0 * (2 as f64).ln()).sqrt().log2();
    debug!("log2_std_upper_bound: {}", log2_std_upper_bound);
    debug!("total_log2_std_before_poly_eval: {}", total_log2_std_before_poly_eval);
    let max_log_interpolate_degree = 2. * (log2_std_upper_bound - total_log2_std_before_poly_eval);
    assert!(max_log_interpolate_degree >= 0.);
    let max_interpolate_degree = (2.0 as f64).powf(max_log_interpolate_degree).floor() as usize;
    std::cmp::min(max_interpolate_degree as usize, poly_len as usize)

}

pub fn params_rgswpir_given_interpolate_degree(input_num_items: usize, interpolate_degree: usize, input_item_size_bits: usize) -> (Params, usize, (usize, usize, usize)) {

    let poly_len_log2 = 11;
    let poly_len = 1 << poly_len_log2; 
    let p = 12289;
    let log_p = (p as f64).log2().floor() as usize;

    let input_item_num_pts = (input_item_size_bits as f64 / log_p as f64).ceil() as usize; // -> number of pt modului required to represent one item

    let total_db_num_pts = (((input_num_items * input_item_size_bits) as f64) / log_p as f64).ceil() as usize; // -> total number of pt moduli required to represent the database
    // let sqrt_num_db_pts = (total_db_num_pts as f64).sqrt().floor() as usize; // -> sqrt of the previous line

    let mut c = ((total_db_num_pts * 56) as f64 / (interpolate_degree * poly_len * poly_len * (20 + 28)) as f64).sqrt().floor() as usize;
    if c == 0 {
        c = 1;
    }

    let col_size = c * interpolate_degree * poly_len;
    let new_item_size_num_pts = round_up_to_multiple_of(col_size, input_item_num_pts); // -> rounded up 
    let new_num_items = (total_db_num_pts as f64 / new_item_size_num_pts as f64).ceil() as usize;
    
    // needs to be at least 8 for code to work correctly (becuase of AlignedMemory)
    let db_rows = if new_num_items >= 8 {
        new_num_items
    } else {
        8
    };
    
    // number of required rlwe ciphertexts (in first layer)
    let db_cols_poly = (new_item_size_num_pts as f64 / (poly_len as f64)).ceil() as usize;

    let nu_1 = db_rows.next_power_of_two().trailing_zeros() as usize - poly_len_log2;
    debug!("chose nu_1: {}", nu_1);

    let q2_bits = 28; // modulus after packing
    let t_exp_left = 3;

    let mut params = internal_params_for(poly_len, nu_1, 0, p, q2_bits, t_exp_left, DEF_MOD_STR);
    params.instances = db_cols_poly;
    (params, interpolate_degree, (db_rows, 1, (db_cols_poly*poly_len)*log_p))
}

pub fn params_rgswpir_given_input_size_and_dim0(input_num_items: usize, input_item_size_bits: usize, dim0: usize) -> (Params, usize, (usize, usize, usize)) {

    let poly_len_log2 = 11;
    let poly_len = 1 << poly_len_log2; 
    // let p = 12289;
    // let p = 65537;
    let p = 65535;
    // let p = 61441;
    // let log_p = (p as f64).log2().floor() as usize;
    let log_p = 16;
    let q2_bits = 28; // modulus after packing
    let t_exp_left = 3;
    let modulus = (268369921u64*249561089u64) as f64;

    let max_interpolate_degree = max_interpolate_degree(modulus, dim0 as f64, p as f64, t_exp_left as f64, t_exp_left as f64, poly_len as f64) as usize;
    assert!(max_interpolate_degree > 1);

    let bits_per_poly = (poly_len * log_p) as f64;

    let mut factor = (bits_per_poly as f64 / input_item_size_bits as f64).floor() as usize;
    if factor == 0 {
        factor = 1;
    }
    let input_num_items = (input_num_items as f64 / factor as f64).ceil() as usize;
    let input_item_size_bits = input_item_size_bits * factor;

    let padded_item_size_num_bits = ((input_item_size_bits as f64) / bits_per_poly).ceil() as usize * bits_per_poly as usize; 
    let padded_item_num_pts = (padded_item_size_num_bits as f64 / log_p as f64).ceil() as usize; // -> number of pt modului required to represent one item

    let dim1_lower_bound = padded_item_num_pts * (input_num_items as f64 / dim0 as f64).ceil() as usize; 
    let mut current_dim1 = padded_item_num_pts;
    let mut interpolate_degree = 1;
    while current_dim1 < dim1_lower_bound {
        interpolate_degree *= 2;
        current_dim1 *= 2;
        if 2*interpolate_degree > max_interpolate_degree {
            break;
        }
    };

    let new_item_size_num_pts = round_up_to_multiple_of(dim1_lower_bound, current_dim1);

    // needs to be at least 8 for code to work correctly (becuase of AlignedMemory)
    let db_rows = if dim0 >= 8 {
        dim0
    } else {
        8
    };
    
    // number of required rlwe ciphertexts (in first layer)
    let db_cols_poly = (new_item_size_num_pts as f64 / (poly_len as f64)).ceil() as usize;

    let nu_1 = db_rows.next_power_of_two().trailing_zeros() as usize - poly_len_log2;

    let mut params = internal_params_for(poly_len, nu_1, 0, p, q2_bits, t_exp_left, DEF_MOD_STR);
    params.instances = db_cols_poly;
    (params, interpolate_degree, (db_rows, 1, new_item_size_num_pts*log_p))
}

pub fn params_rgswpir_given_input_size_and_dim0_small(input_num_items: usize, input_item_size_bits: usize, dim0: usize) -> (Params, usize, (usize, usize, usize)) {

    let poly_len_log2 = 10;
    let poly_len = 1 << poly_len_log2; 
    // let p = 12289;
    // let p = 17;
    let p = 65;
    // let p = 65537;
    let log_p = (p as f64).log2().floor() as usize;
    let q2_bits = 28; // modulus after packing
    let t_exp_left = 12;
    pub const CUSTOM_DEF_MOD_STR: &str = "[\"268369921\"]";
    let modulus = 268369921.;

    let max_interpolate_degree = max_interpolate_degree(modulus, dim0 as f64, p as f64, t_exp_left as f64, t_exp_left as f64, poly_len as f64) as usize;
    assert!(max_interpolate_degree > 1);

    let bits_per_poly = (poly_len * log_p) as f64;

    let mut factor = (bits_per_poly as f64 / input_item_size_bits as f64).floor() as usize;
    if factor == 0 {
        factor = 1;
    }
    let input_num_items = (input_num_items as f64 / factor as f64).ceil() as usize;
    let input_item_size_bits = input_item_size_bits * factor;


    let padded_item_size_num_bits = ((input_item_size_bits as f64) / bits_per_poly).ceil() as usize * bits_per_poly as usize; 
    let padded_item_num_pts = (padded_item_size_num_bits as f64 / log_p as f64).ceil() as usize; // -> number of pt modului required to represent one item

    let dim1_lower_bound = padded_item_num_pts * (input_num_items as f64 / dim0 as f64).ceil() as usize; 
    let mut current_dim1 = padded_item_num_pts;
    let mut interpolate_degree = 1;
    while current_dim1 < dim1_lower_bound {
        interpolate_degree *= 2;
        current_dim1 *= 2;
        if 2*interpolate_degree > max_interpolate_degree {
            break;
        }
    };

    let new_item_size_num_pts = round_up_to_multiple_of(dim1_lower_bound, current_dim1);

    // needs to be at least 8 for code to work correctly (becuase of AlignedMemory)
    let db_rows = if dim0 >= 8 {
        dim0
    } else {
        8
    };
    
    // number of required rlwe ciphertexts (in first layer)
    let db_cols_poly = (new_item_size_num_pts as f64 / (poly_len as f64)).ceil() as usize;

    let nu_1 = db_rows.next_power_of_two().trailing_zeros() as usize - poly_len_log2;


    let mut params = internal_params_for(poly_len, nu_1, 0, p, q2_bits, t_exp_left, CUSTOM_DEF_MOD_STR);
    params.instances = db_cols_poly;
    (params, interpolate_degree, (db_rows, 1, new_item_size_num_pts*log_p))
}




use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};

// ---------------- probe additions: timers and memory accounting only ----------------
#[repr(C)]
struct ProbeTimespec { tv_sec: i64, tv_nsec: i64 }
#[repr(C)]
#[derive(Clone, Copy)]
struct ProbeMallinfo2 { arena: usize, ordblks: usize, smblks: usize, hblks: usize, hblkhd: usize,
    usmblks: usize, fsmblks: usize, uordblks: usize, fordblks: usize, keepcost: usize }
extern "C" {
    fn clock_gettime(clk: i32, tp: *mut ProbeTimespec) -> i32;
    fn mallinfo2() -> ProbeMallinfo2;
    fn malloc_trim(pad: usize) -> i32;
}
fn probe_clock(clk: i32) -> f64 {
    let mut t = ProbeTimespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { clock_gettime(clk, &mut t); }
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}
fn thread_cpu() -> f64 { probe_clock(3) }
fn process_cpu() -> f64 { probe_clock(2) }
fn mallinfo_json() -> serde_json::Value {
    let m = unsafe { mallinfo2() };
    serde_json::json!({"arena": m.arena, "hblkhd": m.hblkhd, "uordblks": m.uordblks, "fordblks": m.fordblks,
        "keepcost": m.keepcost, "in_use_bytes": m.uordblks + m.hblkhd})
}
fn ntt_bytes(m: &PolyMatrixNTT) -> usize { m.data.len() * 8 }
fn raw_bytes(m: &PolyMatrixRaw) -> usize { m.data.len() * 8 }
fn packparams_bytes(p: &PackParams) -> usize {
    p.tables.iter().map(|t| t.len() * 8).sum::<usize>() + p.gen_pows.len() * 8 + ntt_bytes(&p.mod_inv_poly)
        + p.monomial_ntts.iter().map(ntt_bytes).sum::<usize>() + p.neg_monomial_ntts.iter().map(ntt_bytes).sum::<usize>()
}
fn memprobe(backend: &YServer<u16>, offline: &OfflinePrecomputedValues, out: &str) {
    let db = backend.db_buf_aligned.len() * 8;
    let groups: Vec<usize> = offline.precomp_inspir_vec.iter().map(|p| raw_bytes(&p.a_hat) + ntt_bytes(&p.bold_t_condensed)
        + ntt_bytes(&p.bold_t_bar_condensed) + ntt_bytes(&p.bold_t_hat_condensed)).collect();
    let precomp: usize = groups.iter().sum();
    let k = &offline.offline_packing_keys;
    let keys: usize = [&k.w_mask, &k.v_mask, &k.w_all, &k.w_bar_all].iter()
        .map(|o| o.as_ref().map(ntt_bytes).unwrap_or(0)).sum();
    let pack: usize = backend.packing_params_set.values().map(packparams_bytes).sum::<usize>()
        + backend.half_packing_params_set.values().map(packparams_bytes).sum::<usize>();
    let cdks: usize = offline.precomp.iter().map(|(a, b, c)| ntt_bytes(a) + b.iter().map(ntt_bytes).sum::<usize>()
        + c.iter().map(|v| v.len() * 8).sum::<usize>()).sum();
    let before_smaps = memory_snapshot();
    let before_malloc = mallinfo_json();
    let t = Instant::now();
    let trimmed = unsafe { malloc_trim(0) };
    let trim_s = t.elapsed().as_secs_f64();
    let after_smaps = memory_snapshot();
    let after_malloc = mallinfo_json();
    write_json(&format!("{}/MEMPROBE.json", out), &serde_json::json!({
        "structural_bytes": {"db_interpolated_u16": db, "precomp_inspir_vec": precomp,
            "offline_packing_keys": keys, "packing_params_sets": pack, "cdks_precomp_placeholders": cdks,
            "total": db + precomp + keys + pack + cdks},
        "precomp_groups": groups.len(), "precomp_bytes_per_group": groups.first().copied().unwrap_or(0),
        "before_trim": {"smaps_rollup_kib": before_smaps, "mallinfo2": before_malloc},
        "after_trim": {"smaps_rollup_kib": after_smaps, "mallinfo2": after_malloc},
        "malloc_trim_returned": trimmed, "malloc_trim_s": trim_s,
        "scope": "Retained server state after database-dependent preprocessing, before any query."}));
}

fn batch_client(args: &Args, params: Params, degree: usize) {
    use std::sync::{Barrier, Mutex};
    assert!(args.record_file.is_none(), "Client must not receive the server database path");
    let gamma = params.poly_len;
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let db_cols = params.instances * params.poly_len;
    let c = db_cols / gamma / degree;
    let record_limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = db_rows * degree;
    let sockets: Vec<String> = args.socket.split(',').map(|s| s.to_string()).collect();
    let nservers = sockets.len();
    let m = args.target_records.len();
    let round_threads: Vec<usize> = args.round_threads.clone();
    let rounds = round_threads.len();
    let maxt = *round_threads.iter().max().unwrap();
    assert!(m % nservers == 0 && rounds > 0 && maxt > 0);
    let wall0 = Instant::now();
    let cpu0 = process_cpu();
    let public_pack_params = PackParams::new(&params, gamma);
    let public_context_s = wall0.elapsed().as_secs_f64();
    let public_context_cpu_s = process_cpu() - cpu0;
    let mut streams: Vec<UnixStream> = sockets.iter().map(|s| UnixStream::connect(s).unwrap()).collect();
    let requests: Vec<Mutex<Option<(Vec<u8>, usize)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let responses: Vec<Mutex<Option<Vec<Vec<u8>>>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let outputs: Vec<Mutex<Option<(Vec<u64>, Vec<u8>, serde_json::Value)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let barrier = Barrier::new(maxt + 1);
    let mut round_reports = Vec::new();
    let mut per_server_trials: Vec<Vec<serde_json::Value>> = vec![Vec::new(); nservers];
    let mut server_trial_counter = vec![0usize; nservers];
    let targets = &args.target_records;
    std::thread::scope(|s| {
        for w in 0..maxt {
            let params = &params;
            let public_pack_params = &public_pack_params;
            let requests = &requests;
            let responses = &responses;
            let outputs = &outputs;
            let barrier = &barrier;
            let round_threads = &round_threads;
            s.spawn(move || {
                for round in 0..rounds {
                    let tr = round_threads[round];
                    let my_jobs: Vec<usize> = if w < tr { (w..m).step_by(tr).collect() } else { Vec::new() };
                    let mut clients: Vec<Client> = Vec::with_capacity(my_jobs.len());
                    let mut init_t = Vec::with_capacity(my_jobs.len());
                    barrier.wait();
                    for _ in &my_jobs {
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        clients.push(Client::init(params));
                        init_t.push((w0.elapsed().as_secs_f64(), thread_cpu() - c0));
                    }
                    let mut ys = Vec::with_capacity(my_jobs.len());
                    for (idx, client) in clients.iter_mut().enumerate() {
                        let i = my_jobs[idx];
                        let target_record = targets[i];
                        let target_row = target_record % db_rows;
                        let target_sub_col = (target_record / db_rows) % degree;
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        client.generate_secret_keys();
                        let sk_reg = client.get_sk_reg();
                        let packing_keys = if gamma <= params.poly_len / 2 {
                            PackingKeys::init(public_pack_params, sk_reg, W_SEED)
                        } else {
                            PackingKeys::init_full(public_pack_params, sk_reg, W_SEED, V_SEED)
                        };
                        let keygen = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let y_client = YClient::new(client, params);
                        let mut ct_gsw_body = PolyMatrixNTT::zero(params, 1, 2 * params.t_gsw);
                        let bits_per = get_bits_per(params, params.t_gsw);
                        for j in 0..params.t_gsw {
                            let mut sigma = PolyMatrixRaw::zero(params, 1, 1);
                            let exponent = (2 * params.poly_len * target_sub_col / degree) % (2 * params.poly_len);
                            sigma.get_poly_mut(0, 0)[exponent % params.poly_len] = if exponent < params.poly_len {
                                1u64 << (bits_per * j)
                            } else {
                                params.modulus - (1u64 << (bits_per * j))
                            };
                            let sigma_ntt = sigma.ntt();
                            let ct = y_client.client().encrypt_matrix_reg(
                                &sigma_ntt,
                                &mut ChaCha20Rng::from_entropy(),
                                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j+1]),
                            );
                            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j + 1);
                            let prod = &y_client.client().get_sk_reg().ntt() * &sigma_ntt;
                            let ct = &y_client.client().encrypt_matrix_reg(
                                &prod,
                                &mut ChaCha20Rng::from_entropy(),
                                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j]),
                            );
                            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j);
                        }
                        let rgsw = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let query_row = y_client.generate_query_over_prime(SEED_0, params.db_dim_1, PackingType::InspiRING, target_row);
                        assert_eq!(query_row.len(), db_rows);
                        let query = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let packed_query_row = pack_query(params, &query_row);
                        let pack = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let (request, key_bytes) = serialize_everything(params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
                        let serialize = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        *requests[i].lock().unwrap() = Some((request, key_bytes));
                        let t = serde_json::json!({
                            "init_wall_s": init_t[idx].0, "init_cpu_s": init_t[idx].1,
                            "keygen_wall_s": keygen.0, "keygen_cpu_s": keygen.1,
                            "rgsw_encrypt_wall_s": rgsw.0, "rgsw_encrypt_cpu_s": rgsw.1,
                            "query_encrypt_wall_s": query.0, "query_encrypt_cpu_s": query.1,
                            "pack_wall_s": pack.0, "pack_cpu_s": pack.1,
                            "serialize_wall_s": serialize.0, "serialize_cpu_s": serialize.1,
                            "worker": w});
                        ys.push((i, y_client, t));
                    }
                    barrier.wait();
                    barrier.wait();
                    for (i, y_client, mut t) in ys.into_iter() {
                        let target_record = targets[i];
                        let record_limb_offset = (target_record / logical_slots) * record_limbs;
                        let blobs = responses[i].lock().unwrap().take().unwrap();
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let results: Vec<_> = blobs.iter().map(|blob| PolyMatrixRaw::recover_how_many(
                            params, params.get_q_prime_1(), params.get_q_prime_2(), gamma, blob)).collect();
                        let recover = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let fields = results.iter().flat_map(|ct| {
                            decrypt_ct_reg_measured(y_client.client(), params, &ct.ntt(), gamma).as_slice()[..gamma].to_vec()
                        }).collect::<Vec<_>>();
                        let decrypt = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let recovered = decode_record_15(&fields[record_limb_offset..record_limb_offset+record_limbs], args.record_bytes);
                        let decode = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let o = t.as_object_mut().unwrap();
                        o.insert("recover_wall_s".into(), recover.0.into()); o.insert("recover_cpu_s".into(), recover.1.into());
                        o.insert("decrypt_wall_s".into(), decrypt.0.into()); o.insert("decrypt_cpu_s".into(), decrypt.1.into());
                        o.insert("decode_wall_s".into(), decode.0.into()); o.insert("decode_cpu_s".into(), decode.1.into());
                        *outputs[i].lock().unwrap() = Some((fields, recovered, t));
                    }
                    barrier.wait();
                }
            });
        }
        for round in 0..rounds {
            barrier.wait();
            let (g0, gc0) = (Instant::now(), process_cpu());
            barrier.wait();
            let (gen_wall, gen_cpu) = (g0.elapsed().as_secs_f64(), process_cpu() - gc0);
            let reqs: Vec<(Vec<u8>, usize)> = (0..m).map(|i| requests[i].lock().unwrap().take().unwrap()).collect();
            let mut per_server: Vec<Vec<usize>> = vec![Vec::new(); nservers];
            for i in 0..m { per_server[i % nservers].push(i); }
            let io0 = Instant::now();
            let reports: Vec<Vec<(usize, serde_json::Value, usize)>> = std::thread::scope(|s2| {
                let handles: Vec<_> = streams.iter_mut().zip(per_server.iter()).map(|(stream, idxs)| {
                    let reqs = &reqs;
                    let responses = &responses;
                    s2.spawn(move || {
                        let mut out = Vec::new();
                        for &i in idxs {
                            write_frame(stream, &reqs[i].0);
                            let mut cnt = [0u8; 8];
                            stream.read_exact(&mut cnt).unwrap();
                            let cnt = u64::from_le_bytes(cnt) as usize;
                            assert_eq!(cnt, c);
                            let blobs: Vec<Vec<u8>> = (0..cnt).map(|_| read_frame(stream)).collect();
                            let rb: usize = blobs.iter().map(|b| b.len()).sum();
                            *responses[i].lock().unwrap() = Some(blobs);
                            let report: serde_json::Value = serde_json::from_slice(&read_frame(stream)).unwrap();
                            out.push((i, report, rb));
                        }
                        out
                    })
                }).collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let io_wall = io0.elapsed().as_secs_f64();
            barrier.wait();
            let (d0, dc0) = (Instant::now(), process_cpu());
            barrier.wait();
            let (dec_wall, dec_cpu) = (d0.elapsed().as_secs_f64(), process_cpu() - dc0);
            for (k, rep) in reports.iter().enumerate() {
                for (i, report, rb) in rep {
                    let t = server_trial_counter[k];
                    server_trial_counter[k] += 1;
                    let (fields, recovered, timing) = outputs[*i].lock().unwrap().take().unwrap();
                    let folder = format!("{}/server{}", args.out, k);
                    std::fs::write(format!("{}/trial_{}.fields.u64", folder, t),
                        fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                    std::fs::write(format!("{}/trial_{}.recovered.bin", folder, t), recovered).unwrap();
                    let (request, key_bytes) = &reqs[*i];
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    std::hash::Hasher::write(&mut hasher, &request[..*key_bytes]);
                    let fingerprint = std::hash::Hasher::finish(&hasher);
                    let mut row = timing.clone();
                    let o = row.as_object_mut().unwrap();
                    o.insert("trial".into(), t.into());
                    o.insert("warmup".into(), (t == 0).into());
                    o.insert("target".into(), targets[*i].into());
                    o.insert("round".into(), round.into());
                    o.insert("round_threads".into(), round_threads[round].into());
                    o.insert("job".into(), (*i).into());
                    o.insert("server".into(), report.clone());
                    o.insert("request_bytes".into(), request.len().into());
                    o.insert("key_bytes".into(), (*key_bytes).into());
                    o.insert("response_bytes".into(), (*rb).into());
                    o.insert("public_key_fingerprint64".into(), format!("{:016x}", fingerprint).into());
                    per_server_trials[k].push(row);
                }
            }
            round_reports.push(serde_json::json!({"round": round, "threads": round_threads[round],
                "gen_wall_s": gen_wall, "gen_process_cpu_s": gen_cpu, "io_wall_s": io_wall,
                "decode_wall_s": dec_wall, "decode_process_cpu_s": dec_cpu}));
            eprintln!("round {} threads {} gen {:.3}s decode {:.3}s io {:.3}s", round, round_threads[round], gen_wall, dec_wall, io_wall);
        }
    });
    for k in 0..nservers {
        write_json(&format!("{}/server{}/CLIENT.json", args.out, k), &serde_json::json!({
            "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "pid": std::process::id(),
            "client_public_context_s": public_context_s, "record_count": args.record_count,
            "record_bytes": args.record_bytes, "db_rows": db_rows, "degree": degree,
            "response_limbs": c * gamma, "record_limbs": record_limbs, "trials": per_server_trials[k]}));
    }
    write_json(&format!("{}/BATCH.json", args.out), &serde_json::json!({
        "servers": nservers, "jobs_per_round": m, "round_threads": round_threads,
        "public_context_s": public_context_s, "public_context_process_cpu_s": public_context_cpu_s,
        "rounds": round_reports,
        "scope": "Per-bucket client work of client() split into timed sub-steps; GEN = all jobs' key generation, RGSW and query encryption, packing, serialization; DECODE = recovery, decryption, decoding; I/O with the servers happens between them and is not client computation."}));
}

// ---------------- baseline_x3_0927: keys generated ahead of the query ----------------
// Same per-bucket client operations as batch_client, reordered. In a "pre" round everything that
// does not depend on the target record (Client::init, the secret key, the packing key, the key part
// of the request, YClient::new) runs in a PRE phase that ends before any query is formed; the GEN
// phase then does only the target-dependent work (RGSW selector, first-dimension query, packing, and
// serialization of the query part behind the precomputed key bytes). A "rel" round runs the
// released order of batch_client unchanged. The request bytes of the split path are checked once,
// at start-up, to be identical to serialize_everything's. PackingKeys::init_full is replicated
// statement for statement so that its PackParams clone is timed apart from the key crypto.

fn init_full_timed<'a>(
    packing_params: &PackParams<'a>,
    sk_reg: &PolyMatrixRaw<'a>,
    w_seed: [u8; 32],
    v_seed: [u8; 32],
) -> (PackingKeys<'a>, (f64, f64), (f64, f64)) {
    let (w0, c0) = (Instant::now(), thread_cpu());
    let w_mask: PolyMatrixNTT<'_> = PolyMatrixNTT::random_rng(
        &packing_params.params,
        1,
        packing_params.params.t_exp_left,
        &mut ChaCha20Rng::from_seed(w_seed),
    );
    let v_mask: PolyMatrixNTT<'_> = PolyMatrixNTT::random_rng(
        &packing_params.params,
        1,
        packing_params.params.t_exp_left,
        &mut ChaCha20Rng::from_seed(v_seed),
    );
    let y_body = generate_ksk_body(
        &packing_params.params,
        &sk_reg,
        packing_params.gen_pows[1],
        &w_mask,
        &mut ChaCha20Rng::from_entropy(),
    );
    let z_body = generate_ksk_body(
        &packing_params.params,
        &sk_reg,
        2 * packing_params.params.poly_len - 1,
        &v_mask,
        &mut ChaCha20Rng::from_entropy(),
    );
    let y_body_condensed = condense_matrix(&packing_params.params, &y_body);
    let z_body_condensed = condense_matrix(&packing_params.params, &z_body);
    let crypto = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
    let (w0, c0) = (Instant::now(), thread_cpu());
    let copied = packing_params.clone();
    let copy = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
    (PackingKeys {
        packing_type: PackingType::InspiRING,
        packing_params: Some(copied),
        full_key: true,
        y_body: Some(y_body),
        z_body: Some(z_body),
        y_body_condensed: Some(y_body_condensed),
        z_body_condensed: Some(z_body_condensed),
        expanded: false,
        y_all_condensed: None,
        y_bar_all_condensed: None,
        params: None,
        pack_pub_params_row_1s: vec![],
        fake_pack_pub_params: vec![],
    }, crypto, copy)
}

// The key part of serialize_everything, byte for byte.
fn serialize_key_part(params: &Params, packing_keys: &PackingKeys<'_>) -> Vec<u8> {
    let mut all_u64 = Vec::new();
    for i in 0..params.t_exp_left {
        for k in 0..params.poly_len {
            all_u64.push(packing_keys.y_body_condensed.as_ref().unwrap().get_poly(0, i)[k]);
            all_u64.push(packing_keys.z_body_condensed.as_ref().unwrap().get_poly(0, i)[k]);
        }
    }
    all_u64.iter().flat_map(|&n| n.to_ne_bytes()).collect()
}

// The query part of serialize_everything, appended to precomputed key bytes.
fn serialize_query_part(params: &Params, key_bytes: &[u8], packed_query_row: &AlignedMemory64,
                        ct_gsw_body: &PolyMatrixNTT<'_>) -> Vec<u8> {
    let mut all_u64 = Vec::new();
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    for i in 0..db_rows {
        all_u64.push(packed_query_row[i]);
    }
    for i in 0..2*params.t_gsw {
        let poly = ct_gsw_body.get_poly(0, i);
        for k in 0..2*params.poly_len {
            all_u64.push(poly[k]);
        }
    }
    let mut request = Vec::with_capacity(key_bytes.len() + all_u64.len() * 8);
    request.extend_from_slice(key_bytes);
    request.extend(all_u64.iter().flat_map(|&n| n.to_ne_bytes()));
    request
}

fn rgsw_selector<'a>(y_client: &YClient<'a>, params: &'a Params, target_sub_col: usize, degree: usize) -> PolyMatrixNTT<'a> {
    let mut ct_gsw_body = PolyMatrixNTT::zero(params, 1, 2 * params.t_gsw);
    let bits_per = get_bits_per(params, params.t_gsw);
    for j in 0..params.t_gsw {
        let mut sigma = PolyMatrixRaw::zero(params, 1, 1);
        let exponent = (2 * params.poly_len * target_sub_col / degree) % (2 * params.poly_len);
        sigma.get_poly_mut(0, 0)[exponent % params.poly_len] = if exponent < params.poly_len {
            1u64 << (bits_per * j)
        } else {
            params.modulus - (1u64 << (bits_per * j))
        };
        let sigma_ntt = sigma.ntt();
        let ct = y_client.client().encrypt_matrix_reg(
            &sigma_ntt,
            &mut ChaCha20Rng::from_entropy(),
            &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j+1]),
        );
        ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j + 1);
        let prod = &y_client.client().get_sk_reg().ntt() * &sigma_ntt;
        let ct = &y_client.client().encrypt_matrix_reg(
            &prod,
            &mut ChaCha20Rng::from_entropy(),
            &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j]),
        );
        ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j);
    }
    ct_gsw_body
}

fn split_request_selftest(params: &Params, public_pack_params: &PackParams, degree: usize) -> usize {
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let mut client = Client::init(params);
    client.generate_secret_keys();
    let sk_reg = client.get_sk_reg();
    let packing_keys = PackingKeys::init_full(public_pack_params, sk_reg, W_SEED, V_SEED);
    let y_client = YClient::new(&mut client, params);
    let ct_gsw_body = rgsw_selector(&y_client, params, 1 % degree, degree);
    let query_row = y_client.generate_query_over_prime(SEED_0, params.db_dim_1, PackingType::InspiRING, 3 % db_rows);
    assert_eq!(query_row.len(), db_rows);
    let packed_query_row = pack_query(params, &query_row);
    let key_bytes = serialize_key_part(params, &packing_keys);
    let split = serialize_query_part(params, &key_bytes, &packed_query_row, &ct_gsw_body);
    let (original, key_len) = serialize_everything(params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
    assert_eq!(key_len, key_bytes.len(), "key part length differs");
    assert!(original == split, "split request differs from serialize_everything");
    original.len()
}

fn pre_client(args: &Args, params: Params, degree: usize) {
    use std::sync::{Barrier, Mutex};
    assert!(args.record_file.is_none(), "Client must not receive the server database path");
    let gamma = params.poly_len;
    assert!(gamma > params.poly_len / 2, "full packing key path only");
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let db_cols = params.instances * params.poly_len;
    let c = db_cols / gamma / degree;
    let record_limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = db_rows * degree;
    let sockets: Vec<String> = args.socket.split(',').map(|s| s.to_string()).collect();
    let nservers = sockets.len();
    let m = args.target_records.len();
    let round_threads: Vec<usize> = args.round_threads.clone();
    let round_modes: Vec<String> = args.round_modes.clone();
    let rounds = round_threads.len();
    assert_eq!(round_modes.len(), rounds);
    assert!(round_modes.iter().all(|x| x == "pre" || x == "rel"));
    let maxt = *round_threads.iter().max().unwrap();
    assert!(m % nservers == 0 && rounds > 0 && maxt > 0);
    let wall0 = Instant::now();
    let cpu0 = process_cpu();
    let public_pack_params = PackParams::new(&params, gamma);
    let public_context_s = wall0.elapsed().as_secs_f64();
    let public_context_cpu_s = process_cpu() - cpu0;
    let selftest_request_bytes = split_request_selftest(&params, &public_pack_params, degree);
    eprintln!("selftest: split request == serialize_everything ({} bytes)", selftest_request_bytes);
    let mut streams: Vec<UnixStream> = sockets.iter().map(|s| UnixStream::connect(s).unwrap()).collect();
    let requests: Vec<Mutex<Option<(Vec<u8>, usize)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let responses: Vec<Mutex<Option<Vec<Vec<u8>>>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let outputs: Vec<Mutex<Option<(Vec<u64>, Vec<u8>, serde_json::Value)>>> = (0..m).map(|_| Mutex::new(None)).collect();
    let barrier = Barrier::new(maxt + 1);
    let mut round_reports = Vec::new();
    let mut per_server_trials: Vec<Vec<serde_json::Value>> = vec![Vec::new(); nservers];
    let mut server_trial_counter = vec![0usize; nservers];
    let targets = &args.target_records;
    std::thread::scope(|s| {
        for w in 0..maxt {
            let params = &params;
            let public_pack_params = &public_pack_params;
            let requests = &requests;
            let responses = &responses;
            let outputs = &outputs;
            let barrier = &barrier;
            let round_threads = &round_threads;
            let round_modes = &round_modes;
            s.spawn(move || {
                for round in 0..rounds {
                    let tr = round_threads[round];
                    let pre = round_modes[round] == "pre";
                    let my_jobs: Vec<usize> = if w < tr { (w..m).step_by(tr).collect() } else { Vec::new() };
                    // two vectors so that the borrow held by the YClients of one mode never meets the other mode's pushes
                    let mut clients_pre: Vec<Client> = Vec::with_capacity(my_jobs.len());
                    let mut clients_rel: Vec<Client> = Vec::with_capacity(my_jobs.len());
                    let mut init_t = Vec::with_capacity(my_jobs.len());
                    let mut ys: Vec<(usize, YClient, serde_json::Value)> = Vec::with_capacity(my_jobs.len());
                    // ---------------- PRE (query-independent; empty in a "rel" round) ----------------
                    barrier.wait();
                    let mut pre_ys: Vec<(YClient, Vec<u8>, serde_json::Value)> = Vec::with_capacity(my_jobs.len());
                    if pre {
                        for _ in &my_jobs {
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            clients_pre.push(Client::init(params));
                            init_t.push((w0.elapsed().as_secs_f64(), thread_cpu() - c0));
                        }
                        for (idx, client) in clients_pre.iter_mut().enumerate() {
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            client.generate_secret_keys();
                            let secret = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let sk_reg = client.get_sk_reg();
                            let (packing_keys, crypto, ppcopy) = init_full_timed(public_pack_params, sk_reg, W_SEED, V_SEED);
                            // the released serialize_everything(&mut packing_keys.clone(), ..) clones the keys
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let keys_clone = packing_keys.clone();
                            let kclone = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let key_bytes = serialize_key_part(params, &keys_clone);
                            let kser = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            drop(keys_clone);
                            let kclone_drop = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            drop(packing_keys);
                            let keys_drop = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let y_client = YClient::new(client, params);
                            let ynew = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            // top level: the sub-steps both modes share (warm_minimal.verify summarizes them);
                            // mode_steps: the mode-specific sub-steps
                            let t = serde_json::json!({"mode": "pre",
                                "init_wall_s": init_t[idx].0, "init_cpu_s": init_t[idx].1,
                                "mode_steps": {
                                "pre_secret_wall_s": secret.0, "pre_secret_cpu_s": secret.1,
                                "pre_keygen_crypto_wall_s": crypto.0, "pre_keygen_crypto_cpu_s": crypto.1,
                                "pre_keygen_packparams_copy_wall_s": ppcopy.0, "pre_keygen_packparams_copy_cpu_s": ppcopy.1,
                                "pre_serialize_keys_clone_wall_s": kclone.0, "pre_serialize_keys_clone_cpu_s": kclone.1,
                                "pre_serialize_key_part_wall_s": kser.0, "pre_serialize_key_part_cpu_s": kser.1,
                                "pre_serialize_keys_clone_drop_wall_s": kclone_drop.0, "pre_serialize_keys_clone_drop_cpu_s": kclone_drop.1,
                                "pre_keys_drop_wall_s": keys_drop.0, "pre_keys_drop_cpu_s": keys_drop.1,
                                "pre_yclient_new_wall_s": ynew.0, "pre_yclient_new_cpu_s": ynew.1},
                                "worker": w});
                            pre_ys.push((y_client, key_bytes, t));
                        }
                    }
                    barrier.wait();
                    // ---------------- GEN (after the query exists) ----------------
                    barrier.wait();
                    if pre {
                        for (idx, (y_client, key_bytes, mut t)) in pre_ys.into_iter().enumerate() {
                            let i = my_jobs[idx];
                            let target_record = targets[i];
                            let target_row = target_record % db_rows;
                            let target_sub_col = (target_record / db_rows) % degree;
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let ct_gsw_body = rgsw_selector(&y_client, params, target_sub_col, degree);
                            let rgsw = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let query_row = y_client.generate_query_over_prime(SEED_0, params.db_dim_1, PackingType::InspiRING, target_row);
                            assert_eq!(query_row.len(), db_rows);
                            let query = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let packed_query_row = pack_query(params, &query_row);
                            let pack = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let request = serialize_query_part(params, &key_bytes, &packed_query_row, &ct_gsw_body);
                            let serialize = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            *requests[i].lock().unwrap() = Some((request, key_bytes.len()));
                            let o = t.as_object_mut().unwrap();
                            o.insert("rgsw_encrypt_wall_s".into(), rgsw.0.into()); o.insert("rgsw_encrypt_cpu_s".into(), rgsw.1.into());
                            o.insert("query_encrypt_wall_s".into(), query.0.into()); o.insert("query_encrypt_cpu_s".into(), query.1.into());
                            o.insert("pack_wall_s".into(), pack.0.into()); o.insert("pack_cpu_s".into(), pack.1.into());
                            let ms = o.get_mut("mode_steps").unwrap().as_object_mut().unwrap();
                            ms.insert("serialize_query_part_wall_s".into(), serialize.0.into()); ms.insert("serialize_query_part_cpu_s".into(), serialize.1.into());
                            ys.push((i, y_client, t));
                        }
                    } else {
                        for _ in &my_jobs {
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            clients_rel.push(Client::init(params));
                            init_t.push((w0.elapsed().as_secs_f64(), thread_cpu() - c0));
                        }
                        for (idx, client) in clients_rel.iter_mut().enumerate() {
                            let i = my_jobs[idx];
                            let target_record = targets[i];
                            let target_row = target_record % db_rows;
                            let target_sub_col = (target_record / db_rows) % degree;
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            client.generate_secret_keys();
                            let sk_reg = client.get_sk_reg();
                            let packing_keys = PackingKeys::init_full(public_pack_params, sk_reg, W_SEED, V_SEED);
                            let keygen = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let y_client = YClient::new(client, params);
                            let ct_gsw_body = rgsw_selector(&y_client, params, target_sub_col, degree);
                            let rgsw = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let query_row = y_client.generate_query_over_prime(SEED_0, params.db_dim_1, PackingType::InspiRING, target_row);
                            assert_eq!(query_row.len(), db_rows);
                            let query = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let packed_query_row = pack_query(params, &query_row);
                            let pack = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            let (request, key_bytes) = serialize_everything(params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
                            let serialize = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            *requests[i].lock().unwrap() = Some((request, key_bytes));
                            let (w0, c0) = (Instant::now(), thread_cpu());
                            drop(packing_keys);
                            let keys_drop = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                            let t = serde_json::json!({"mode": "rel",
                                "init_wall_s": init_t[idx].0, "init_cpu_s": init_t[idx].1,
                                "rgsw_encrypt_wall_s": rgsw.0, "rgsw_encrypt_cpu_s": rgsw.1,
                                "query_encrypt_wall_s": query.0, "query_encrypt_cpu_s": query.1,
                                "pack_wall_s": pack.0, "pack_cpu_s": pack.1,
                                "mode_steps": {
                                "keygen_wall_s": keygen.0, "keygen_cpu_s": keygen.1,
                                "serialize_wall_s": serialize.0, "serialize_cpu_s": serialize.1,
                                "keys_drop_wall_s": keys_drop.0, "keys_drop_cpu_s": keys_drop.1},
                                "worker": w});
                            ys.push((i, y_client, t));
                        }
                    }
                    barrier.wait();
                    // ---------------- DEC ----------------
                    barrier.wait();
                    for (i, y_client, mut t) in ys.into_iter() {
                        let target_record = targets[i];
                        let record_limb_offset = (target_record / logical_slots) * record_limbs;
                        let blobs = responses[i].lock().unwrap().take().unwrap();
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let results: Vec<_> = blobs.iter().map(|blob| PolyMatrixRaw::recover_how_many(
                            params, params.get_q_prime_1(), params.get_q_prime_2(), gamma, blob)).collect();
                        let recover = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let fields = results.iter().flat_map(|ct| {
                            decrypt_ct_reg_measured(y_client.client(), params, &ct.ntt(), gamma).as_slice()[..gamma].to_vec()
                        }).collect::<Vec<_>>();
                        let decrypt = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let (w0, c0) = (Instant::now(), thread_cpu());
                        let recovered = decode_record_15(&fields[record_limb_offset..record_limb_offset+record_limbs], args.record_bytes);
                        let decode = (w0.elapsed().as_secs_f64(), thread_cpu() - c0);
                        let o = t.as_object_mut().unwrap();
                        o.insert("recover_wall_s".into(), recover.0.into()); o.insert("recover_cpu_s".into(), recover.1.into());
                        o.insert("decrypt_wall_s".into(), decrypt.0.into()); o.insert("decrypt_cpu_s".into(), decrypt.1.into());
                        o.insert("decode_wall_s".into(), decode.0.into()); o.insert("decode_cpu_s".into(), decode.1.into());
                        *outputs[i].lock().unwrap() = Some((fields, recovered, t));
                    }
                    barrier.wait();
                }
            });
        }
        for round in 0..rounds {
            let t_round0 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            barrier.wait();
            let (p0, pc0) = (Instant::now(), process_cpu());
            let t_pre0 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            barrier.wait();
            let (pre_wall, pre_cpu) = (p0.elapsed().as_secs_f64(), process_cpu() - pc0);
            barrier.wait();
            let (g0, gc0) = (Instant::now(), process_cpu());
            let t_gen0 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            barrier.wait();
            let (gen_wall, gen_cpu) = (g0.elapsed().as_secs_f64(), process_cpu() - gc0);
            let t_gen1 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            let reqs: Vec<(Vec<u8>, usize)> = (0..m).map(|i| requests[i].lock().unwrap().take().unwrap()).collect();
            let mut per_server: Vec<Vec<usize>> = vec![Vec::new(); nservers];
            for i in 0..m { per_server[i % nservers].push(i); }
            let io0 = Instant::now();
            let reports: Vec<Vec<(usize, serde_json::Value, usize)>> = std::thread::scope(|s2| {
                let handles: Vec<_> = streams.iter_mut().zip(per_server.iter()).map(|(stream, idxs)| {
                    let reqs = &reqs;
                    let responses = &responses;
                    s2.spawn(move || {
                        let mut out = Vec::new();
                        for &i in idxs {
                            write_frame(stream, &reqs[i].0);
                            let mut cnt = [0u8; 8];
                            stream.read_exact(&mut cnt).unwrap();
                            let cnt = u64::from_le_bytes(cnt) as usize;
                            assert_eq!(cnt, c);
                            let blobs: Vec<Vec<u8>> = (0..cnt).map(|_| read_frame(stream)).collect();
                            let rb: usize = blobs.iter().map(|b| b.len()).sum();
                            *responses[i].lock().unwrap() = Some(blobs);
                            let report: serde_json::Value = serde_json::from_slice(&read_frame(stream)).unwrap();
                            out.push((i, report, rb));
                        }
                        out
                    })
                }).collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let io_wall = io0.elapsed().as_secs_f64();
            barrier.wait();
            let (d0, dc0) = (Instant::now(), process_cpu());
            let t_dec0 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            barrier.wait();
            let (dec_wall, dec_cpu) = (d0.elapsed().as_secs_f64(), process_cpu() - dc0);
            let t_dec1 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
            for (k, rep) in reports.iter().enumerate() {
                for (i, report, rb) in rep {
                    let t = server_trial_counter[k];
                    server_trial_counter[k] += 1;
                    let (fields, recovered, timing) = outputs[*i].lock().unwrap().take().unwrap();
                    let folder = format!("{}/server{}", args.out, k);
                    std::fs::write(format!("{}/trial_{}.fields.u64", folder, t),
                        fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                    std::fs::write(format!("{}/trial_{}.recovered.bin", folder, t), recovered).unwrap();
                    let (request, key_bytes) = &reqs[*i];
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    std::hash::Hasher::write(&mut hasher, &request[..*key_bytes]);
                    let fingerprint = std::hash::Hasher::finish(&hasher);
                    let mut row = timing.clone();
                    let o = row.as_object_mut().unwrap();
                    o.insert("trial".into(), t.into());
                    o.insert("warmup".into(), (t == 0).into());
                    o.insert("target".into(), targets[*i].into());
                    o.insert("round".into(), round.into());
                    o.insert("round_threads".into(), round_threads[round].into());
                    o.insert("round_mode".into(), round_modes[round].clone().into());
                    o.insert("job".into(), (*i).into());
                    o.insert("server".into(), report.clone());
                    o.insert("request_bytes".into(), request.len().into());
                    o.insert("key_bytes".into(), (*key_bytes).into());
                    o.insert("response_bytes".into(), (*rb).into());
                    o.insert("public_key_fingerprint64".into(), format!("{:016x}", fingerprint).into());
                    per_server_trials[k].push(row);
                }
            }
            round_reports.push(serde_json::json!({"round": round, "threads": round_threads[round],
                "mode": round_modes[round], "t_round_start": t_round0, "t_pre_start": t_pre0,
                "t_gen_start": t_gen0, "t_gen_end": t_gen1, "t_dec_start": t_dec0, "t_dec_end": t_dec1,
                "pre_wall_s": pre_wall, "pre_process_cpu_s": pre_cpu,
                "gen_wall_s": gen_wall, "gen_process_cpu_s": gen_cpu, "io_wall_s": io_wall,
                "decode_wall_s": dec_wall, "decode_process_cpu_s": dec_cpu}));
            eprintln!("round {} mode {} threads {} pre {:.3}s gen {:.3}s decode {:.3}s io {:.3}s", round, round_modes[round],
                round_threads[round], pre_wall, gen_wall, dec_wall, io_wall);
        }
    });
    for k in 0..nservers {
        write_json(&format!("{}/server{}/CLIENT.json", args.out, k), &serde_json::json!({
            "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "pid": std::process::id(),
            "client_public_context_s": public_context_s, "record_count": args.record_count,
            "record_bytes": args.record_bytes, "db_rows": db_rows, "degree": degree,
            "response_limbs": c * gamma, "record_limbs": record_limbs, "trials": per_server_trials[k]}));
    }
    write_json(&format!("{}/BATCH.json", args.out), &serde_json::json!({
        "servers": nservers, "jobs_per_round": m, "round_threads": round_threads, "round_modes": round_modes,
        "public_context_s": public_context_s, "public_context_process_cpu_s": public_context_cpu_s,
        "selftest_split_request_equal_bytes": selftest_request_bytes,
        "rounds": round_reports,
        "scope": "pre round: PRE = Client::init, secret key, packing key (crypto, then the PackParams clone of init_full), the released serialize-time PackingKeys clone, key-part serialization, drops, YClient::new; GEN = RGSW selector, first-dimension query, pack, query-part serialization. rel round: the released batch_client order, PRE empty. DECODE = recovery, decryption, decoding. I/O with the servers happens between GEN and DECODE and is not client computation."}));
}

#[derive(Parser, Debug)]
struct Args {
    #[clap(long)] role: String,
    #[clap(long)] socket: String,
    #[clap(long)] record_file: Option<String>,
    #[clap(long)] record_count: usize,
    #[clap(long)] record_bytes: usize,
    #[clap(long, value_delimiter = ',')] target_records: Vec<usize>,
    #[clap(long, default_value_t = 0)] query_count: usize,
    #[clap(long, default_value_t = 2048)] dim0: usize,
    #[clap(long, default_value_t = 1)] warmup_trials: usize,
    #[clap(long)] out: String,
    #[clap(long, value_delimiter = ',', default_value = "1")] round_threads: Vec<usize>,
    #[clap(long, value_delimiter = ',', default_value = "pre")] round_modes: Vec<String>,
}

fn write_frame(stream: &mut UnixStream, bytes: &[u8]) {
    stream.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
    stream.write_all(bytes).unwrap();
}

fn read_frame(stream: &mut UnixStream) -> Vec<u8> {
    let mut header = [0u8; 8];
    stream.read_exact(&mut header).unwrap();
    let size = u64::from_le_bytes(header) as usize;
    assert!(size <= 1 << 30);
    let mut bytes = vec![0u8; size];
    stream.read_exact(&mut bytes).unwrap();
    bytes
}

fn write_json(path: &str, value: &serde_json::Value) {
    let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(path).unwrap();
    file.write_all(&serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn memory_snapshot() -> serde_json::Value {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap();
    let mut result = serde_json::Map::new();
    for line in text.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() == 3 && fields[2] == "kB" {
            result.insert(fields[0].trim_end_matches(':').into(), fields[1].parse::<u64>().unwrap().into());
        }
    }
    serde_json::Value::Object(result)
}

fn server(args: &Args, params: Params, degree: usize) {
    let started = Instant::now();
    let raw = std::fs::read(args.record_file.as_ref().unwrap()).unwrap();
    assert_eq!(raw.len(), args.record_count * args.record_bytes);
    let rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let cols = params.instances * params.poly_len;
    let gamma = params.poly_len;
    let limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = rows * degree;
    let mut matrix = vec![0u16; rows * cols];
    for (rid, record) in raw.chunks_exact(args.record_bytes).enumerate() {
        let row = rid % rows;
        let sub = (rid / rows) % degree;
        let offset = (rid / logical_slots) * limbs;
        for (j, limb) in encode_record_15(record).into_iter().enumerate() {
            let position = offset + j;
            let col = (position / gamma) * degree * gamma + sub * gamma + position % gamma;
            matrix[col * rows + row] = limb;
        }
    }
    let matrix_s = started.elapsed().as_secs_f64();
    let context_started = Instant::now();
    let backend = YServer::<u16>::new_rgswpir(&params, &matrix, degree);
    let context_s = context_started.elapsed().as_secs_f64();
    drop(matrix);
    drop(raw);
    let offline_started = Instant::now();
    let offline = backend.perform_offline_precomputation_simplepir(gamma, None, false);
    let offline_s = offline_started.elapsed().as_secs_f64();
    if std::env::var("COURIER_MEMPROBE").is_ok() { memprobe(&backend, &offline, &args.out); }
    let listener = UnixListener::bind(&args.socket).unwrap();
    write_json(&format!("{}/READY.json", args.out), &serde_json::json!({
        "pid": std::process::id(), "matrix_s": matrix_s, "server_context_s": context_s,
        "database_dependent_offline_s": offline_s, "memory_kib": memory_snapshot(),
        "scope": "This bucket only is resident. No database-dependent state is sent to the client."
    }));
    let (mut stream, _) = listener.accept().unwrap();
    let mut reports = Vec::new();
    for trial in 0..args.query_count + args.warmup_trials {
        let request = read_frame(&mut stream);
        let start = Instant::now();
        let (mut keys, query, gsw) = deserialize_everything(&params, request, &backend.packing_params_set[&gamma]);
        let request_deserialize_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let response = backend.perform_online_computation_simplepir_and_rgsw(
            degree, query.as_slice(), gsw, &offline, &mut keys, None);
        let evaluate_and_response_encode_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        stream.write_all(&(response.len() as u64).to_le_bytes()).unwrap();
        for blob in &response { write_frame(&mut stream, blob); }
        let response_write_s = start.elapsed().as_secs_f64();
        let report = serde_json::json!({"trial": trial,
            "server_request_deserialize_s": request_deserialize_s,
            "server_evaluate_and_response_encode_s": evaluate_and_response_encode_s,
            "server_response_write_s": response_write_s,
            "response_bytes": response.iter().map(|v| v.len()).sum::<usize>()});
        write_frame(&mut stream, &serde_json::to_vec(&report).unwrap());
        reports.push(report);
    }
    write_json(&format!("{}/SERVER.json", args.out), &serde_json::json!({
        "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "trials": reports,
        "memory_kib": memory_snapshot(), "server_public_params_cached": true,
        "scope": "Database-dependent preprocessing excluded from every online timer; local Unix socket transport, no WAN."
    }));
}

fn client(args: &Args, params: Params, degree: usize) {
    assert!(args.record_file.is_none(), "Client must not receive the server database path");
    let gamma = params.poly_len;
    let db_rows = 1 << (params.db_dim_1 + params.poly_len_log2);
    let db_cols = params.instances * params.poly_len;
    let c = db_cols / gamma / degree;
    let record_limbs = (args.record_bytes * 8 + 14) / 15;
    let logical_slots = db_rows * degree;
    let packing_type = PackingType::InspiRING;
    let public_start = Instant::now();
    let public_pack_params = PackParams::new(&params, gamma);
    let public_context_s = public_start.elapsed().as_secs_f64();
    let public_memory = memory_snapshot();
    let mut stream = UnixStream::connect(&args.socket).unwrap();
    let mut reports = Vec::new();
    for trial in 0..args.target_records.len() + args.warmup_trials {
        let warmup = trial < args.warmup_trials;
        let target_record = args.target_records[if warmup { 0 } else { trial - args.warmup_trials }];
        let target_row = target_record % db_rows;
        let target_sub_col = (target_record / db_rows) % degree;
        let record_limb_offset = (target_record / logical_slots) * record_limbs;
        let online = Instant::now();
        let start = Instant::now();
        let mut client = Client::init(&params);
        let client_init_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        client.generate_secret_keys();
        let sk_reg = client.get_sk_reg();

        let packing_keys = match packing_type {
            PackingType::InspiRING => {
                if gamma <= params.poly_len / 2 {
                    PackingKeys::init(&public_pack_params, sk_reg, W_SEED)
                } else {
                    PackingKeys::init_full(&public_pack_params, sk_reg, W_SEED, V_SEED)
                }
            },
            PackingType::CDKS => {
                PackingKeys::init_cdks(&params, sk_reg, STATIC_SEED_2)
            },
            PackingType::NoPacking => {
                panic!("Shouldn't be here");
            }
        };

        let y_client = YClient::new(&mut client, &params);
        let mut ct_gsw_body = PolyMatrixNTT::zero(&params, 1, 2 * params.t_gsw);
        debug!("t_gsw: {}", params.t_gsw);

        let bits_per = get_bits_per(&params, params.t_gsw);
        for j in 0..params.t_gsw {
            let mut sigma = PolyMatrixRaw::zero(&params, 1, 1);
            let exponent = (2 * params.poly_len * target_sub_col / degree) % (2 * params.poly_len);
            sigma.get_poly_mut(0, 0)[exponent % params.poly_len] = if exponent < params.poly_len {
                1u64 << (bits_per * j)
            } else {
                params.modulus - (1u64 << (bits_per * j))
            };
            let sigma_ntt = sigma.ntt();
            let ct = y_client.client().encrypt_matrix_reg(
                &sigma_ntt,
                &mut ChaCha20Rng::from_entropy(),
                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j+1]),
            );
            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j + 1);
            
            let prod = &y_client.client().get_sk_reg().ntt() * &sigma_ntt;
            let ct = &y_client.client().encrypt_matrix_reg(
                &prod,
                &mut ChaCha20Rng::from_entropy(),
                &mut ChaCha20Rng::from_seed(RGSW_SEEDS[2*j]),
            );
            ct_gsw_body.copy_into(&ct.submatrix(1, 0, 1, 1), 0, 2 * j);
        }        

        let pub_params_size = packing_keys.get_size_bytes();
        debug!("RGSW Size: {} B", get_vec_pm_size_bytes(&[ct_gsw_body.clone()]));
        debug!("pub params size: {} bytes", pub_params_size);

        let query_row = y_client.generate_query_over_prime(
            SEED_0,
            params.db_dim_1,
            packing_type,
            target_row,
        );

        // assert_eq!(query_row.len(), (params.poly_len + 1) * db_rows);
        // let query_row_last_row: &[u64] = &query_row[params.poly_len * db_rows..];
        assert_eq!(query_row.len(), db_rows);
        let query_row_last_row = &query_row;
        
        assert_eq!(query_row_last_row.len(), db_rows);
        let packed_query_row = pack_query(&params, query_row_last_row);

        let query_size =
            ((packed_query_row.len() as f64 * params.modulus_log2 as f64) / 8.0).ceil() as usize
            + get_vec_pm_size_bytes(&[ct_gsw_body.clone()]);


        let query_generate_with_fresh_keys_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (request, key_bytes) = serialize_everything(&params, &mut packing_keys.clone(), packed_query_row, ct_gsw_body);
        let request_serialize_s = start.elapsed().as_secs_f64();
        let request_bytes = request.len();
        let io = Instant::now();
        write_frame(&mut stream, &request);
        let mut count = [0u8; 8];
        stream.read_exact(&mut count).unwrap();
        let count = u64::from_le_bytes(count) as usize;
        assert_eq!(count, c);
        let responses: Vec<_> = (0..count).map(|_| read_frame(&mut stream)).collect();
        let request_write_until_response_received_s = io.elapsed().as_secs_f64();
        let start = Instant::now();
        let results: Vec<_> = responses.iter().map(|blob| PolyMatrixRaw::recover_how_many(
            &params, params.get_q_prime_1(), params.get_q_prime_2(), gamma, blob)).collect();
        let response_recover_ciphertext_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let fields = results.iter().flat_map(|ct| {
            decrypt_ct_reg_measured(y_client.client(), &params, &ct.ntt(), gamma).as_slice()[..gamma].to_vec()
        }).collect::<Vec<_>>();
        let decrypt_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let recovered = decode_record_15(&fields[record_limb_offset..record_limb_offset+record_limbs], args.record_bytes);
        let bytes_decode_s = start.elapsed().as_secs_f64();
        let warm_bucket_wall_s = online.elapsed().as_secs_f64();
        // Server diagnostics and correctness output are outside the online interval.
        let server_report: serde_json::Value = serde_json::from_slice(&read_frame(&mut stream)).unwrap();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hasher::write(&mut hasher, &request[..key_bytes]);
        let fingerprint = std::hash::Hasher::finish(&hasher);
        std::fs::write(format!("{}/trial_{}.fields.u64", args.out, trial),
            fields.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        std::fs::write(format!("{}/trial_{}.recovered.bin", args.out, trial), recovered).unwrap();
        reports.push(serde_json::json!({"trial": trial, "warmup": warmup, "target": target_record,
            "client_init_s": client_init_s, "client_query_generate_with_fresh_keys_s": query_generate_with_fresh_keys_s,
            "client_request_serialize_s": request_serialize_s,
            "client_request_write_until_response_received_s": request_write_until_response_received_s,
            "client_response_recover_ciphertext_s": response_recover_ciphertext_s,
            "client_decrypt_s": decrypt_s, "client_bytes_decode_s": bytes_decode_s,
            "warm_single_bucket_wall_s": warm_bucket_wall_s, "server": server_report,
            "request_bytes": request_bytes, "key_bytes": key_bytes,
            "response_bytes": responses.iter().map(|v| v.len()).sum::<usize>(),
            "public_key_fingerprint64": format!("{:016x}", fingerprint),
            "after_response_memory_kib": memory_snapshot()}));
    }
    write_json(&format!("{}/CLIENT.json", args.out), &serde_json::json!({
        "status": "COMPLETED_PENDING_EXTERNAL_PARITY", "pid": std::process::id(),
        "client_public_context_s": public_context_s, "public_context_memory_kib": public_memory,
        "record_count": args.record_count, "record_bytes": args.record_bytes,
        "db_rows": db_rows, "degree": degree, "response_limbs": c * gamma,
        "record_limbs": record_limbs, "trials": reports,
        "scope": "Fresh keys per query. Isolated client process never reads server database. One resident server bucket, not a full PBC search. Unix socket, no WAN. Snapshot/file-output/validation excluded from online interval."
    }));
}

fn main() {
    let args = Args::parse();
    env_logger::init();
    record_codec_selftest();
    assert!(args.record_count > 0 && args.record_bytes > 0);
    assert!(args.target_records.iter().all(|&x| x < args.record_count));
    assert!(args.warmup_trials <= 1 && args.dim0 >= 2048 && args.dim0.is_power_of_two());
    let limbs = (args.record_bytes * 8 + 14) / 15;
    let (params, degree, _) = params_rgswpir_given_input_size_and_dim0(args.record_count, limbs * 16, args.dim0);
    match args.role.as_str() {
        "server" => {
            assert!(args.target_records.is_empty() && args.query_count > 0);
            server(&args, params, degree)
        },
        "batchclient" => {
            assert!(!args.target_records.is_empty());
            batch_client(&args, params, degree)
        },
        "preclient" => {
            assert!(!args.target_records.is_empty());
            pre_client(&args, params, degree)
        },
        "client" => {
            assert!(!args.target_records.is_empty());
            client(&args, params, degree)
        },
        _ => panic!("Role must be server or client"),
    }
}
