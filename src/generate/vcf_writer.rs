//! VCF writer for simulated variants produced by the `ngs generate` subcommand.

use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::path::Path;

use anyhow::Context;

use crate::generate::variants::Variant;
use crate::generate::variants::VariantType;

/// Write a VCF 4.2 file containing all `variants` to `path`.
///
/// The VCF includes:
/// - Standard meta-information lines (`##fileformat`, `##source`)
/// - One `##contig` line per chromosome from `sequence_names`/`sequence_lengths`
/// - INFO meta-lines for `AF` and `VARTYPE`
/// - One data record per variant, sorted by chromosome then position (the
///   input `variants` slice is assumed to already be sorted in that order, as
///   produced by [`generate_variants`](super::variants::generate_variants))
///
/// Positions in the output are 1-based (VCF spec). The REF and ALT alleles
/// follow standard VCF anchor-base conventions for indels.
///
/// # Arguments
///
/// * `path` — Destination file path for the VCF.
/// * `variants` — Slice of simulated variants to write.
/// * `sequence_names` — Ordered list of chromosome names (for `##contig` lines).
/// * `sequence_lengths` — Parallel list of chromosome lengths.
pub fn write_vcf(
    path: &Path,
    variants: &[Variant],
    sequence_names: &[String],
    sequence_lengths: &[usize],
) -> anyhow::Result<()> {
    let file = File::create(path)
        .with_context(|| format!("could not create VCF file: {}", path.display()))?;
    let mut writer = BufWriter::new(file);

    // ---- Header ----
    writeln!(writer, "##fileformat=VCFv4.2")?;
    writeln!(writer, "##source=ngs")?;

    for (name, length) in sequence_names.iter().zip(sequence_lengths.iter()) {
        writeln!(writer, "##contig=<ID={},length={}>", name, length)?;
    }

    writeln!(
        writer,
        "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Simulated allele frequency\">"
    )?;
    writeln!(
        writer,
        "##INFO=<ID=VARTYPE,Number=1,Type=String,Description=\"Variant type (SNV, INS, DEL)\">"
    )?;

    writeln!(
        writer,
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
    )?;

    // ---- Records ----
    for variant in variants {
        let ref_str =
            std::str::from_utf8(&variant.ref_allele).context("REF allele is not valid UTF-8")?;
        let alt_str =
            std::str::from_utf8(&variant.alt_allele).context("ALT allele is not valid UTF-8")?;

        // VCF positions are 1-based.
        let pos_1based = variant.pos + 1;

        let vartype = match variant.variant_type {
            VariantType::Snv => "SNV",
            VariantType::Insertion => "INS",
            VariantType::Deletion => "DEL",
        };

        writeln!(
            writer,
            "{}\t{}\t.\t{}\t{}\t.\tPASS\tAF={:.4};VARTYPE={}",
            variant.chrom, pos_1based, ref_str, alt_str, variant.allele_freq, vartype,
        )?;
    }

    writer.flush().context("could not flush VCF writer")?;
    Ok(())
}
