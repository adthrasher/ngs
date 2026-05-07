//! Data structures and logic for simulating small biological variants (SNVs
//! and Indels) during read generation.

use std::collections::HashMap;

use noodles::fasta::record::Sequence;
use rand::prelude::*;
use rand_distr::Bernoulli;
use rand_distr::Distribution;
use rand_distr::Geometric;
use rand_distr::Uniform;

/// The type of a simulated variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VariantType {
    /// A single nucleotide variant.
    Snv,
    /// An insertion of one or more bases relative to the reference.
    Insertion,
    /// A deletion of one or more bases relative to the reference.
    Deletion,
}

impl VariantType {
    /// Returns a string label suitable for VCF INFO fields.
    pub fn as_str(&self) -> &'static str {
        match self {
            VariantType::Snv => "SNV",
            VariantType::Insertion => "INS",
            VariantType::Deletion => "DEL",
        }
    }
}

/// A single simulated small variant.
#[derive(Debug, Clone)]
pub struct Variant {
    /// Chromosome / contig name (matches the FASTA record name).
    pub chrom: String,

    /// 0-based position on the reference sequence.
    pub pos: usize,

    /// Reference allele bases.
    pub ref_allele: Vec<u8>,

    /// Alternate allele bases.
    pub alt_allele: Vec<u8>,

    /// Allele frequency, drawn randomly from Uniform(0.1, 0.9).
    pub allele_freq: f64,

    /// The type of this variant.
    pub variant_type: VariantType,
}

/// Maximum indel size (in bases) — hard cap applied after sampling from the
/// geometric distribution.
const MAX_INDEL_SIZE: usize = 50;

/// Random uppercase nucleotide bases used when generating insertion sequences.
const BASES: &[u8] = b"ACGT";

/// Generate a random nucleotide sequence of `length` bases.
fn random_sequence(length: usize, rng: &mut ThreadRng) -> Vec<u8> {
    (0..length)
        .map(|_| *BASES.choose(rng).unwrap())
        .collect()
}

/// Randomly pick an alternate SNV base that is different from `ref_base`.
fn random_snv_alt(ref_base: u8, rng: &mut ThreadRng) -> u8 {
    loop {
        let alt = *BASES.choose(rng).unwrap();
        if alt != ref_base.to_ascii_uppercase() {
            return alt;
        }
    }
}

/// Generate random small variants (SNVs and Indels) across all sequences in
/// `sequences`.
///
/// For each base position on each chromosome:
/// - An SNV is generated with probability `snv_rate`.
/// - An Indel is generated with probability `indel_rate`.
///
/// A position may produce at most one SNV and at most one Indel independently.
/// Positions where the reference base is `N` (or `n`) are skipped for SNVs.
///
/// Indel sizes are drawn from a `Geometric(indel_size_p)` distribution, capped
/// at [`MAX_INDEL_SIZE`]. Insertions and deletions are equally likely.
///
/// The allele frequency for each variant is drawn from `Uniform(0.1, 0.9)`.
///
/// # Arguments
///
/// * `sequences` — Reference sequences keyed by chromosome name.
/// * `sequence_names` — Ordered chromosome names (determines VCF sort order).
/// * `snv_rate` — Expected SNVs per reference base.
/// * `indel_rate` — Expected Indels per reference base.
/// * `indel_size_p` — Geometric distribution parameter for indel size.
/// * `rng` — Random number generator.
pub fn generate_variants(
    sequences: &HashMap<String, Sequence>,
    sequence_names: &[String],
    snv_rate: f64,
    indel_rate: f64,
    indel_size_p: f64,
    rng: &mut ThreadRng,
) -> Vec<Variant> {
    let mut variants: Vec<Variant> = Vec::new();

    let snv_dist = Bernoulli::new(snv_rate).expect("snv_rate must be in [0, 1]");
    let indel_dist = Bernoulli::new(indel_rate).expect("indel_rate must be in [0, 1]");
    let indel_size_dist = Geometric::new(indel_size_p).expect("indel_size_p must be in (0, 1]");
    let af_dist = Uniform::new(0.1f64, 0.9f64);

    for chrom in sequence_names {
        let sequence = match sequences.get(chrom) {
            Some(s) => s,
            None => continue,
        };

        let seq_bytes = sequence.as_ref();
        let seq_len = seq_bytes.len();

        let mut pos = 0usize;
        while pos < seq_len {
            let ref_base = seq_bytes[pos];

            // --- SNV ---
            if snv_dist.sample(rng) {
                // Skip ambiguous bases
                if ref_base != b'N' && ref_base != b'n' {
                    let alt_base = random_snv_alt(ref_base, rng);
                    variants.push(Variant {
                        chrom: chrom.clone(),
                        pos,
                        ref_allele: vec![ref_base],
                        alt_allele: vec![alt_base],
                        allele_freq: af_dist.sample(rng),
                        variant_type: VariantType::Snv,
                    });
                }
            }

            // --- Indel ---
            if indel_dist.sample(rng) {
                // Draw size, convert from u64, cap at MAX_INDEL_SIZE, minimum 1.
                let raw_size = indel_size_dist.sample(rng) as usize;
                let size = raw_size.clamp(1, MAX_INDEL_SIZE);

                let is_insertion: bool = rng.gen_bool(0.5);

                if is_insertion {
                    // REF = anchor base at pos; ALT = anchor base + inserted sequence
                    let mut alt_allele = vec![ref_base];
                    alt_allele.extend(random_sequence(size, rng));
                    variants.push(Variant {
                        chrom: chrom.clone(),
                        pos,
                        ref_allele: vec![ref_base],
                        alt_allele,
                        allele_freq: af_dist.sample(rng),
                        variant_type: VariantType::Insertion,
                    });
                } else {
                    // Deletion: ensure we don't run off the end of the chromosome.
                    let del_end = pos + size;
                    if del_end < seq_len {
                        let ref_allele = seq_bytes[pos..pos + size].to_vec();
                        // ALT = anchor base (first base of deleted region)
                        let alt_allele = vec![ref_base];
                        variants.push(Variant {
                            chrom: chrom.clone(),
                            pos,
                            ref_allele,
                            alt_allele,
                            allele_freq: af_dist.sample(rng),
                            variant_type: VariantType::Deletion,
                        });
                        // Skip past the deleted bases to avoid overlapping variants.
                        pos += size;
                        continue;
                    }
                }
            }

            pos += 1;
        }
    }

    variants
}

/// Build a lookup index from chromosome name to a sorted list of indices into
/// `variants`. This enables O(log n) binary-search range queries during read
/// generation.
///
/// # Arguments
///
/// * `variants` — The full sorted list of variants produced by
///   [`generate_variants`].
pub fn build_variant_index(variants: &[Variant]) -> HashMap<String, Vec<usize>> {
    let mut index: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, v) in variants.iter().enumerate() {
        index.entry(v.chrom.clone()).or_default().push(i);
    }
    index
}

/// Returns the slice of variant indices from `index` whose `pos` falls within
/// `[frag_start, frag_end)`. Uses binary search for efficiency.
///
/// # Arguments
///
/// * `variants` — Full variant list.
/// * `index` — Per-chromosome sorted index built by [`build_variant_index`].
/// * `chrom` — Chromosome to query.
/// * `frag_start` — Inclusive start of the fragment (0-based).
/// * `frag_end` — Exclusive end of the fragment (0-based).
pub fn variants_in_range<'a>(
    variants: &'a [Variant],
    index: &HashMap<String, Vec<usize>>,
    chrom: &str,
    frag_start: usize,
    frag_end: usize,
) -> Vec<&'a Variant> {
    let indices = match index.get(chrom) {
        Some(v) => v,
        None => return vec![],
    };

    // Binary search for the left boundary (first variant with pos >= frag_start).
    let left = indices.partition_point(|&i| variants[i].pos < frag_start);
    // Binary search for the right boundary (first variant with pos >= frag_end).
    let right = indices.partition_point(|&i| variants[i].pos < frag_end);

    indices[left..right]
        .iter()
        .map(|&i| &variants[i])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_variant_type_str() {
        assert_eq!(VariantType::Snv.as_str(), "SNV");
        assert_eq!(VariantType::Insertion.as_str(), "INS");
        assert_eq!(VariantType::Deletion.as_str(), "DEL");
    }

    #[test]
    fn test_random_snv_alt_differs_from_ref() {
        let mut rng = ThreadRng::default();
        for base in b"ACGT" {
            let alt = random_snv_alt(*base, &mut rng);
            assert_ne!(alt, *base);
            assert!(BASES.contains(&alt));
        }
    }

    #[test]
    fn test_build_variant_index() {
        let variants = vec![
            Variant {
                chrom: "chr1".into(),
                pos: 10,
                ref_allele: b"A".to_vec(),
                alt_allele: b"T".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
            Variant {
                chrom: "chr1".into(),
                pos: 20,
                ref_allele: b"C".to_vec(),
                alt_allele: b"G".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
            Variant {
                chrom: "chr2".into(),
                pos: 5,
                ref_allele: b"G".to_vec(),
                alt_allele: b"A".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
        ];

        let index = build_variant_index(&variants);
        assert_eq!(index["chr1"].len(), 2);
        assert_eq!(index["chr2"].len(), 1);
    }

    #[test]
    fn test_variants_in_range() {
        let variants = vec![
            Variant {
                chrom: "chr1".into(),
                pos: 10,
                ref_allele: b"A".to_vec(),
                alt_allele: b"T".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
            Variant {
                chrom: "chr1".into(),
                pos: 20,
                ref_allele: b"C".to_vec(),
                alt_allele: b"G".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
            Variant {
                chrom: "chr1".into(),
                pos: 30,
                ref_allele: b"G".to_vec(),
                alt_allele: b"A".to_vec(),
                allele_freq: 0.5,
                variant_type: VariantType::Snv,
            },
        ];
        let index = build_variant_index(&variants);

        let result = variants_in_range(&variants, &index, "chr1", 15, 25);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].pos, 20);

        let result = variants_in_range(&variants, &index, "chr1", 0, 100);
        assert_eq!(result.len(), 3);

        let result = variants_in_range(&variants, &index, "chr2", 0, 100);
        assert_eq!(result.len(), 0);
    }
}
