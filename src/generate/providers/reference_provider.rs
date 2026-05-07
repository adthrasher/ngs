//! Functionality related to the [`ReferenceGenomeSequenceProvider`]. This provider
//! generates records based on a provided reference genome (typically in the
//! FASTA format). In general, the goal is to simulate the sequencing of the
//! provided reference genome.

use std::collections::HashMap;
use std::fmt::Display;
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use anyhow::bail;
use fasta::record::Sequence;
use noodles::core::Position;
use noodles::fasta;
use noodles::fastq;
use rand::rngs::ThreadRng;
use rand::Rng;
use rand_distr::Bernoulli;
use rand_distr::Distribution;
use rand_distr::Normal;
use rand_distr::WeightedIndex;

use crate::generate::utils;
use crate::generate::utils::NormalDistributionParams;
use crate::generate::utils::PairedRead;
use crate::generate::utils::SeqLen;
use crate::generate::variants::Variant;
use crate::generate::variants::VariantType;
use crate::generate::variants::variants_in_range;
use crate::utils::formats;

use super::simulate_errors;
use super::SequenceProvider;

//========================================//
// Primary implementation and Constructor //
//========================================//

/// The premier struct that implements the `SequenceProvider` trait. Currently,
/// sequence names and lengths are stored redundantly: once in
/// `sequence_names`/`sequence_lengths` and again in `sequences`. This is to
/// simplify the code when picking a random sequence and was an intentional
/// design decision.
pub struct ReferenceGenomeSequenceProvider {
    /// Filename for reference FASTA associated with this provider.
    pub filename: String,

    /// Sequence names stored as a one to one mapping with sequence lengths.
    pub sequence_names: Vec<String>,

    /// Sequence names stored as a one to one mapping with sequence lengths.
    pub sequence_lengths: Vec<usize>,

    /// A hashmap containing a mapping between the sequence name and the
    /// sequence itself.
    pub sequences: HashMap<String, Sequence>,

    /// Distribution to pull sequences from for this reference genome.
    pub sequence_distribution: WeightedIndex<usize>,

    /// Simulate generating a sequencing error every N nucleotides.
    pub error_frequency: usize,

    /// Inner distances are pulled from this defined normal distribution.  
    pub inner_distance_distribution: Normal<f64>,

    /// Assigned read length for the provider.
    pub read_length: usize,

    /// Total size of the reference genome.
    pub total_size: usize,

    /// Weight of this reference genome provider. This will be used in
    /// conjunction with the weights of other reference genome providers to
    /// facilitate random sampling.
    pub weight: usize,

    /// Shared list of simulated variants for this provider. `None` means no
    /// variant simulation is active.
    pub variants: Option<Arc<Vec<Variant>>>,

    /// Per-chromosome index into `variants` for efficient range lookup.
    pub variant_index: Option<Arc<HashMap<String, Vec<usize>>>>,
}

impl ReferenceGenomeSequenceProvider {
    /// Tries to create a new [`ReferenceGenomeSequenceProvider`] from the
    /// provided arguments.
    ///
    /// # Arguments
    ///
    /// * `src` — Path to the reference FASTA for this provider.
    /// * `error_frequency` — Simulate sequencing errors one in every N nucleobases.
    /// * `inner_distance` — Distribution to pull the inner distances from.
    /// * `read_length` — Read length to generate for this provider.
    /// * `weight` — Represents how often this [`ReferenceGenomeSequenceProvider`]
    ///   should be used to generate reads with respect to the other
    ///   [`ReferenceGenomeSequenceProvider`]s passed into the command.
    pub fn try_new<P>(
        src: P,
        error_frequency: usize,
        inner_distance: NormalDistributionParams,
        read_length: usize,
        weight: usize,
    ) -> anyhow::Result<Self>
    where
        P: AsRef<Path>,
    {
        // (1) Instantiates the appropriate FASTA reader based on suffix.
        let mut reader = formats::fasta::open(&src)?;
        let filename = src
            .as_ref()
            .file_name()
            .unwrap() // safe, as we expect this must have a filename.
            .to_string_lossy()
            .to_string();

        // (2) Reads the FASTA sequences into memory for fast lookups and
        // calculates some other useful statistics along the way.

        let mut sequence_names = Vec::new();
        let mut sequence_lengths = Vec::new();
        let mut sequences = HashMap::new();
        let mut total_size = 0usize;

        for result in reader.records() {
            let record = result?;
            let name = String::from(record.name());
            let sequence = record.sequence().clone();
            let sequence_length = sequence.len();

            sequence_names.push(name.clone());
            sequence_lengths.push(sequence_length);
            sequences.insert(name, sequence);
            total_size += sequence_length;
        }

        // (3) Generates a sequence distribution from which to pull a random
        // sequence based on the lengths of the sequences read. This is
        // effectively a uniform distribution across the whole genome.
        let sequence_distribution = WeightedIndex::new(&sequence_lengths).unwrap();

        Ok(Self {
            filename,
            sequence_names,
            sequence_lengths,
            sequences,
            sequence_distribution,
            error_frequency,
            inner_distance_distribution: Normal::from(inner_distance),
            read_length,
            total_size,
            weight,
            variants: None,
            variant_index: None,
        })
    }

    /// Selects a random sequence from the reference FASTA. This includes only the
    /// sequence name and the length of the sequence (things such as the exact position
    /// within the sequence are computed later).
    ///
    /// # Arguments
    ///
    /// * `rng` — A `ThreadRng` used to sample the sequence distribution.
    pub fn random_sequence(&self, rng: &mut ThreadRng) -> SeqLen {
        let index = self.sequence_distribution.sample(rng);
        SeqLen(
            self.sequence_names[index].clone(),
            self.sequence_lengths[index],
        )
    }

    /// Calculates the number of reads needed for a mean coverage of `coverage`. The
    /// calculation is simple and somewhat naive. First, we determine how many reads
    /// would be needed end to end to covere the whole genome one time. Then, we
    /// multiply that by the coverage we'd like. Of course, this does not guarentee that
    /// you will see `coverage`x coverage at any given site of interest.
    ///
    /// # Arguments
    ///
    /// * `coverage` — The desired mean coverage for this generated file.
    pub fn reads_needed_for_coverage(&self, coverage: usize) -> usize {
        coverage * (self.total_size / self.read_length)
    }

    /// Attach a shared variant list and its index to this provider. After
    /// calling this, `generate_read_pair` will stochastically apply variants
    /// to every generated read.
    ///
    /// # Arguments
    ///
    /// * `variants` — Shared, sorted list of variants.
    /// * `index` — Per-chromosome sorted index built from `variants`.
    pub fn set_variants(
        &mut self,
        variants: Arc<Vec<Variant>>,
        index: Arc<HashMap<String, Vec<usize>>>,
    ) {
        self.variants = Some(variants);
        self.variant_index = Some(index);
    }

    /// Apply variants that overlap the fragment `[frag_start, frag_start +
    /// frag_bytes.len())` on `chrom` to `frag_bytes`, returning the modified
    /// byte sequence. Each variant is applied stochastically according to its
    /// allele frequency.
    ///
    /// The returned sequence may be shorter (net deletion) or longer (net
    /// insertion) than `frag_bytes`. The caller is responsible for top-up /
    /// trimming to restore `read_length`.
    ///
    /// # Arguments
    ///
    /// * `chrom` — Chromosome name.
    /// * `frag_start` — 0-based start of the fragment on the reference.
    /// * `frag_bytes` — Reference bases for the fragment.
    /// * `rng` — Random number generator.
    fn apply_variants_to_fragment(
        &self,
        chrom: &str,
        frag_start: usize,
        frag_bytes: &[u8],
        rng: &mut ThreadRng,
    ) -> Vec<u8> {
        let variants = match &self.variants {
            Some(v) => v,
            None => return frag_bytes.to_vec(),
        };
        let index = match &self.variant_index {
            Some(i) => i,
            None => return frag_bytes.to_vec(),
        };

        let frag_end = frag_start + frag_bytes.len();
        let overlapping = variants_in_range(variants, index, chrom, frag_start, frag_end);

        if overlapping.is_empty() {
            return frag_bytes.to_vec();
        }

        let mut output: Vec<u8> = Vec::with_capacity(frag_bytes.len());
        // Cursor into `frag_bytes` (relative to `frag_start`).
        let mut ref_cursor: usize = 0;

        for variant in overlapping {
            let var_offset = variant.pos.saturating_sub(frag_start);

            // Safety: variant index guarantees pos >= frag_start.
            if var_offset >= frag_bytes.len() {
                break;
            }

            // Copy reference bases up to this variant's position.
            if var_offset > ref_cursor {
                output.extend_from_slice(&frag_bytes[ref_cursor..var_offset]);
                ref_cursor = var_offset;
            }

            // Stochastic application based on allele frequency.
            let apply = Bernoulli::new(variant.allele_freq)
                .map(|d| d.sample(rng))
                .unwrap_or(false);

            if apply {
                match variant.variant_type {
                    VariantType::Snv => {
                        // Replace one reference base with the ALT.
                        output.extend_from_slice(&variant.alt_allele);
                        ref_cursor += variant.ref_allele.len();
                    }
                    VariantType::Insertion => {
                        // Emit the full ALT (anchor base + inserted sequence),
                        // consume only the anchor base from the reference.
                        output.extend_from_slice(&variant.alt_allele);
                        ref_cursor += variant.ref_allele.len();
                    }
                    VariantType::Deletion => {
                        // Emit only the ALT anchor base, skip over the deleted
                        // reference bases.
                        output.extend_from_slice(&variant.alt_allele);
                        let del_len = variant.ref_allele.len().min(frag_bytes.len() - ref_cursor);
                        ref_cursor += del_len;
                    }
                }
            } else {
                // REF allele — emit reference bytes as-is.
                let ref_len = variant.ref_allele.len().min(frag_bytes.len() - ref_cursor);
                output.extend_from_slice(&frag_bytes[ref_cursor..ref_cursor + ref_len]);
                ref_cursor += ref_len;
            }
        }

        // Copy any remaining reference bases after the last variant.
        if ref_cursor < frag_bytes.len() {
            output.extend_from_slice(&frag_bytes[ref_cursor..]);
        }

        output
    }
}

//===========================//
// Implementation of Display //
//===========================//

impl Display for ReferenceGenomeSequenceProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{{ ReferenceGenomeSequenceProvider: {{ ")?;
        write!(f, "Name: {}, ", self.filename)?;
        write!(f, "Sequences: {}, ", self.sequence_names.len())?;
        write!(f, "Total Size: {}, ", self.total_size)?;
        write!(f, "Weight: {} ", self.weight)?;
        write!(f, "}} }}")
    }
}

//===========================//
// Implementation of FromStr //
//===========================//

/// This method is pulled out from the actual `FromStr` impl to make the whole
/// system more easily testable.
fn reference_provider_params_from_str(
    s: &str,
) -> Result<
    (PathBuf, usize, NormalDistributionParams, usize, usize),
    <ReferenceGenomeSequenceProvider as FromStr>::Err,
> {
    let parts: Vec<_> = s.split(':').collect();

    if parts.len() != 6 {
        bail!(
            "invalid format for reference genome sequence provider, \
            please check the wiki for the correct format."
        );
    }

    let src = PathBuf::from(parts[0]);
    let error_frequency = match parts[1].parse::<usize>() {
        Ok(result) => result,
        Err(_) => {
            bail!(
                "could not parse the error frequency for reference provider: {}.",
                s
            )
        }
    };

    let mu = match parts[2].parse::<f64>() {
        Ok(result) => result,
        Err(_) => {
            bail!(
            "could not parse the mean for inner distance distribution for reference provider: {}.",
            s
        )
        }
    };

    let sigma = match parts[3].parse::<f64>() {
            Ok(result) => result,
            Err(_) => bail!(
                "could not parse the std deviation for inner distance distribution for reference provider: {}.",
                s
            )
        };

    let read_length = match parts[4].parse::<usize>() {
        Ok(result) => result,
        Err(_) => {
            bail!(
                "could not parse the read length for reference provider: {}.",
                s
            )
        }
    };

    let weight = match parts[5].parse::<usize>() {
        Ok(result) => result,
        Err(_) => {
            bail!("could not parse the weight for reference provider: {}.", s)
        }
    };

    let params = NormalDistributionParams::new(mu, sigma);
    Ok((src, error_frequency, params, read_length, weight))
}

impl FromStr for ReferenceGenomeSequenceProvider {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (src, error_frequency, params, read_length, weight) =
            reference_provider_params_from_str(s)?;
        match ReferenceGenomeSequenceProvider::try_new(
            src,
            error_frequency,
            params,
            read_length,
            weight,
        ) {
            Ok(rsp) => Ok(rsp),
            Err(e) => bail!(e),
        }
    }
}

//====================================//
// Implementation of SequenceProvider //
//====================================//

impl SequenceProvider for ReferenceGenomeSequenceProvider {
    /// Generates a random read pair from a given reference genome.
    ///
    /// When variants have been set via [`set_variants`], each variant
    /// overlapping the fragment is applied stochastically according to its
    /// allele frequency.  Insertions that push a read past `read_length` are
    /// trimmed; deletions that shorten a read are topped up by fetching
    /// additional reference bases from the 3′ end of the original fragment
    /// window.
    ///
    /// # Arguments
    ///
    /// * `read_prefix` — The prefixed name to assign to the read (reads are automatically
    ///   interleaved for convenience).
    fn generate_read_pair(&self, read_prefix: String, read_number: String) -> PairedRead {
        let mut rng = ThreadRng::default();
        let mut forward_sequence: Option<Vec<u8>> = None;
        let mut reverse_sequence: Option<Vec<u8>> = None;

        let mut selected_sequence: Option<String> = None;
        let mut forward_start_position: Option<Position> = None;

        // Generating a read pair can run into a variety of issues. Thus, we loop here
        // until a proper read pair is generated and allow any errors to just reset the
        // loop. This is a very practical strategy to avoiding mysterious errors. Note
        // that the vast majority of calls will see this loop satisfied in one
        // iteration.
        while forward_sequence.is_none() || reverse_sequence.is_none() {
            let random_seq = self.random_sequence(&mut rng);

            let seq = random_seq.get_seq_name();
            let len = random_seq.get_seq_len();

            let min_start = 0usize;
            // at most, read to the end of the chromosome.
            let max_start = len - (self.read_length * 2);
            let start = rng.gen_range(min_start..max_start);
            let mut inner_distance_offset =
                self.inner_distance_distribution.sample(&mut rng).round() as i64;

            // Clamp inner distances so that it can never be less than (mean - 3
            // * std) and never be more than (mean + 3 * std). This helps with
            //   stability and predictability of fragment sizes.

            let lower_bound = (self.inner_distance_distribution.mean()
                - (3.0 * self.inner_distance_distribution.std_dev()).floor())
                as i64;
            let upper_bound = (self.inner_distance_distribution.mean()
                + (3.0 * self.inner_distance_distribution.std_dev()).ceil())
                as i64;

            inner_distance_offset = i64::clamp(inner_distance_offset, lower_bound, upper_bound);

            if let Ok(start_pos) = Position::try_from(start) {
                if let Ok(end_as_isize) = i64::try_from(start + (self.read_length * 2)) {
                    if let Ok(end) = u64::try_from(end_as_isize + inner_distance_offset) {
                        let frag_end = end as usize;
                        if let Ok(end_pos) = Position::try_from(frag_end) {
                            if let Some(chr) = self.sequences.get(seq) {
                                if let Some(sequence) = chr.get(start_pos..end_pos) {
                                    let frag_bytes = sequence.as_ref();

                                    // Apply variants to produce a (possibly
                                    // length-modified) fragment.
                                    let modified_frag = self.apply_variants_to_fragment(
                                        seq,
                                        start,
                                        frag_bytes,
                                        &mut rng,
                                    );

                                    // ---- Forward read ----
                                    let fwd_seq = if modified_frag.len() >= self.read_length {
                                        // Trim to read_length (handles net insertions).
                                        modified_frag[..self.read_length].to_vec()
                                    } else {
                                        // Net deletion — top up from the 3′ end of the
                                        // original fragment window.
                                        let deficit = self.read_length - modified_frag.len();
                                        let topup_start = frag_end;
                                        let topup_end = topup_start + deficit;
                                        if topup_end > len {
                                            // Not enough reference bases — retry.
                                            continue;
                                        }
                                        if let Ok(tu_start_pos) = Position::try_from(topup_start) {
                                            if let Ok(tu_end_pos) = Position::try_from(topup_end) {
                                                if let Some(topup_seq) =
                                                    chr.get(tu_start_pos..tu_end_pos)
                                                {
                                                    let mut fwd = modified_frag.clone();
                                                    fwd.extend_from_slice(topup_seq.as_ref());
                                                    fwd
                                                } else {
                                                    continue;
                                                }
                                            } else {
                                                continue;
                                            }
                                        } else {
                                            continue;
                                        }
                                    };

                                    // ---- Reverse read ----
                                    // The reverse read is taken from the tail of
                                    // the modified fragment (last read_length bases).
                                    // If the fragment is short (net deletion), we
                                    // also top up from the 3′ end.
                                    let rev_candidate: Vec<u8> =
                                        if modified_frag.len() >= self.read_length {
                                            let tail_start =
                                                modified_frag.len() - self.read_length;
                                            modified_frag[tail_start..].to_vec()
                                        } else {
                                            // Fragment shorter than read_length — top up
                                            // as we did for forward.
                                            let deficit = self.read_length - modified_frag.len();
                                            let topup_start = frag_end;
                                            let topup_end = topup_start + deficit;
                                            if topup_end > len {
                                                continue;
                                            }
                                            if let Ok(tu_start_pos) =
                                                Position::try_from(topup_start)
                                            {
                                                if let Ok(tu_end_pos) =
                                                    Position::try_from(topup_end)
                                                {
                                                    if let Some(topup_seq) =
                                                        chr.get(tu_start_pos..tu_end_pos)
                                                    {
                                                        let mut rev = modified_frag.clone();
                                                        rev.extend_from_slice(topup_seq.as_ref());
                                                        // Take the last read_length bases.
                                                        let tail_start = rev
                                                            .len()
                                                            .saturating_sub(self.read_length);
                                                        rev[tail_start..].to_vec()
                                                    } else {
                                                        continue;
                                                    }
                                                } else {
                                                    continue;
                                                }
                                            } else {
                                                continue;
                                            }
                                        };

                                    // Reverse-complement the rev candidate.
                                    match utils::reverse_compliment(&rev_candidate) {
                                        Some(rc) => {
                                            forward_sequence = Some(fwd_seq);
                                            reverse_sequence = Some(rc);
                                            selected_sequence = Some(seq.clone());
                                            forward_start_position = Some(start_pos);
                                        }
                                        None => continue,
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let read_name_one = format!(
            "{}:{}:{}:{}/1",
            &read_prefix,
            selected_sequence.clone().unwrap(),
            forward_start_position.unwrap(),
            &read_number
        );
        let read_name_two = format!(
            "{}:{}:{}:{}/2",
            &read_prefix,
            selected_sequence.unwrap(),
            forward_start_position.unwrap(),
            &read_number
        );

        let fwd_vec = simulate_errors(&forward_sequence.unwrap(), self.error_frequency, &mut rng);
        let rev_vec = simulate_errors(&reverse_sequence.unwrap(), self.error_frequency, &mut rng);

        PairedRead(
            fastq::Record::new(read_name_one, fwd_vec, "J".repeat(self.read_length)),
            fastq::Record::new(read_name_two, rev_vec, "J".repeat(self.read_length)),
        )
    }
}

//=======//
// Tests //
//=======//

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    pub fn test_valid_str() {
        let result = reference_provider_params_from_str("path:20:5.0:6.0:150:100");
        assert!(result.is_ok());

        let (src, error_frequency, params, read_length, weight) = result.unwrap();
        assert_eq!(src, PathBuf::from("path"));
        assert_eq!(error_frequency, 20);
        assert_eq!(params.get_mu(), 5.0);
        assert_eq!(params.get_sigma(), 6.0);
        assert_eq!(read_length, 150);
        assert_eq!(weight, 100);
    }

    #[test]
    pub fn test_invalid_str_malformed() {
        let result = reference_provider_params_from_str("path:20:5.");
        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "invalid format for reference genome sequence provider, please check the wiki for the correct format."
        );
    }

    #[test]
    pub fn test_invalid_str_bad_error_frequency() {
        let result = reference_provider_params_from_str("path:20.0:5.0:6.0:150:100");
        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "could not parse the error frequency for reference provider: path:20.0:5.0:6.0:150:100."
        );
    }

    #[test]
    pub fn test_invalid_str_bad_mean() {
        let result = reference_provider_params_from_str("path:20:err:6.0:150:100");
        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "could not parse the mean for inner distance distribution for reference provider: path:20:err:6.0:150:100."
        );
    }

    #[test]
    pub fn test_invalid_str_bad_std_dev() {
        let result = reference_provider_params_from_str("path:20:5.0:err:150:100");

        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "could not parse the std deviation for inner distance distribution for reference provider: path:20:5.0:err:150:100."
        );
    }

    #[test]
    pub fn test_invalid_str_bad_read_length() {
        let result = reference_provider_params_from_str("path:20:5.0:6.0:false:100");
        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "could not parse the read length for reference provider: path:20:5.0:6.0:false:100."
        );
    }

    #[test]
    pub fn test_invalid_str_bad_weight() {
        let result = reference_provider_params_from_str("path:20:5.0:6.0:150:false");
        assert!(result.is_err());
        assert_eq!(
            result.err().unwrap().to_string(),
            "could not parse the weight for reference provider: path:20:5.0:6.0:150:false."
        );
    }
}
