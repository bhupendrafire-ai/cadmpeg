// SPDX-License-Identifier: Apache-2.0
// Clean-room CATIA V5 product property, material/density, custom user reference
// property, and save-history release chain decoder.
//! Product properties, material/density attributes, user-defined reference
//! properties, and save-history tuples decoded from `V5_CFV2` containers.

use std::collections::BTreeMap;

use cadmpeg_core::bytes::find_from;
use cadmpeg_core::decode::{index_from_u32, View};

use super::body_metadata::{
    declared_outer_stream_bytes, parse_7c05_run, read_catalog_selector, read_vb_int,
    skip_7c0b_value, MAX_PRTCONT_ENTITIES,
};
use super::{
    outer_container_declarations, parse_outer_stream_directory, reconstruct_logical_stream,
    unique_largest_descriptor, OUTER_MAGIC,
};
use crate::catalog;

/// Maximum number of custom user reference properties retained per document.
const MAX_USER_PROPERTIES: usize = 1_024;

/// Maximum byte length admitted for any single decoded property string.
const MAX_PROPERTY_STRING_BYTES: usize = 4_096;

/// Maximum number of chronological save-history release tuples retained.
const MAX_SAVE_HISTORY_ENTRIES: usize = 64;

/// Maximum logical bytes scanned for a `CATProdCont` or outer `Data` property stream.
const MAX_PRODCONT_SCAN_BYTES: usize = 16_777_216;

/// CATIA V5 product `Source` attribute classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatiaProductSource {
    /// Manufactured in-house (`Made`).
    Made,
    /// Purchased / standard catalog item (`Bought`).
    Bought,
    /// Unspecified or unknown (`Unknown`).
    Unknown,
}

/// Decoded CATIA V5 product, material, custom user, and save-history properties.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CatiaProductProperties {
    /// CATIA `PartNumber` property, when non-empty.
    pub part_number: Option<String>,
    /// CATIA `Revision` property, when non-empty.
    pub revision: Option<String>,
    /// CATIA `Nomenclature` property, when non-empty.
    pub nomenclature: Option<String>,
    /// CATIA `Definition` property, when non-empty.
    pub definition: Option<String>,
    /// CATIA `Source` property (`Made`, `Bought`, `Unknown`), when decoded.
    pub source: Option<CatiaProductSource>,
    /// CATIA reference description (`DescriptionRef`), when non-empty.
    pub description_ref: Option<String>,
    /// CATIA instance description (`DescriptionInst`), when non-empty.
    pub description_inst: Option<String>,
    /// Decoded material name from `CATMatCont` or product properties, when present.
    pub material: Option<String>,
    /// Decoded material density in `kg/m³`, when positive and finite.
    pub density_kg_m3: Option<f64>,
    /// Bounded map of custom user reference properties (`UserRefProperties`).
    pub user_ref_properties: BTreeMap<String, String>,
    /// Chronological CATIA release/save-version tuples observed in summary records.
    pub save_history: Vec<String>,
}

impl CatiaProductProperties {
    /// Returns `true` when no property fields were decoded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.part_number.is_none()
            && self.revision.is_none()
            && self.nomenclature.is_none()
            && self.definition.is_none()
            && self.source.is_none()
            && self.description_ref.is_none()
            && self.description_inst.is_none()
            && self.material.is_none()
            && self.density_kg_m3.is_none()
            && self.user_ref_properties.is_empty()
            && self.save_history.is_empty()
    }
}

/// Decode CATIA V5 product properties, material/density metadata, bounded custom
/// `UserRefProperties`, and save-history tuples from a `V5_CFV2` `.CATPart` or
/// `.CATProduct` byte image.
///
/// Returns `None` when the input does not begin with `V5_CFV2\0` or when no
/// property data could be decoded. Never panics on malformed or truncated inputs.
#[must_use]
pub fn decode_v5_product_properties(data: &[u8]) -> Option<CatiaProductProperties> {
    if !data.starts_with(OUTER_MAGIC) {
        return None;
    }

    let mut props = CatiaProductProperties::default();
    props.save_history = decode_save_history(data);

    let outer = parse_outer_stream_directory(data);
    let declarations = outer
        .as_ref()
        .map(|dir| outer_container_declarations(data, dir))
        .unwrap_or_default();

    // 1. Decode ASMPRODUCT + user literal properties from CATProdCont (CATPart)
    //    or outer Data stream (CATProduct).
    if let Some(prod_bytes) =
        declared_outer_stream_bytes(data, outer.as_ref(), &declarations, "CATProdCont")
    {
        if prod_bytes.len() <= MAX_PRODCONT_SCAN_BYTES {
            decode_prodcont_stream(&prod_bytes, &mut props);
        }
    } else if let Some(dir) = outer.as_ref() {
        if let Some(data_desc) =
            unique_largest_descriptor(dir.descriptors.iter().filter(|d| d.name == "Data"))
        {
            let data_stream = reconstruct_logical_stream(data, data_desc, dir.inner);
            if !data_stream.is_empty() && data_stream.len() <= MAX_PRODCONT_SCAN_BYTES {
                decode_prodcont_stream(&data_stream, &mut props);
            }
        }
    }

    // 2. Decode material/density from CATMatCont when declared.
    if let Some(mat_bytes) =
        declared_outer_stream_bytes(data, outer.as_ref(), &declarations, "CATMatCont")
    {
        if mat_bytes.len() <= MAX_PRODCONT_SCAN_BYTES {
            decode_matcont_stream(&mat_bytes, &mut props);
        }
    }

    // 3. Fallback: check CATPrtCont for an explicit positive Density parameter if still unset.
    if props.density_kg_m3.is_none() {
        if let Some(prt_bytes) =
            declared_outer_stream_bytes(data, outer.as_ref(), &declarations, "CATPrtCont")
        {
            if prt_bytes.len() <= MAX_PRODCONT_SCAN_BYTES {
                if let Some(density) = decode_density_from_container(&prt_bytes) {
                    props.density_kg_m3 = Some(density);
                }
            }
        }
    }

    (!props.is_empty()).then_some(props)
}

fn sanitize_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_PROPERTY_STRING_BYTES {
        return Some(trimmed.to_owned());
    }
    let mut end = MAX_PROPERTY_STRING_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let slice = trimmed.get(..end)?.trim();
    (!slice.is_empty()).then(|| slice.to_owned())
}

fn parse_source_kind(raw: &str) -> Option<CatiaProductSource> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "made" => Some(CatiaProductSource::Made),
        "bought" => Some(CatiaProductSource::Bought),
        "unknown" => Some(CatiaProductSource::Unknown),
        _ => None,
    }
}

fn decode_prodcont_stream(stream: &[u8], props: &mut CatiaProductProperties) {
    let Some((raw_entities, end_7c05)) = parse_7c05_run(stream) else {
        return;
    };
    if raw_entities.is_empty() || raw_entities.len() > MAX_PRTCONT_ENTITIES {
        return;
    }
    let Some(pos_7c08) = locate_7c08_after(stream, end_7c05) else {
        return;
    };
    let Some(len_7c08) = pos_7c08
        .checked_add(2)
        .and_then(|off| View::u32_le_at(stream, off))
        .map(index_from_u32)
    else {
        return;
    };
    let Some(pos_after_7c08) = pos_7c08.checked_add(len_7c08) else {
        return;
    };
    let (vb_payload, cat_pos) = locate_7c0b_and_catalog(stream, pos_after_7c08);
    let Some(catalog_slice) = stream.get(cat_pos..) else {
        return;
    };
    let Some(parsed_catalog) = catalog::parse(catalog_slice)
        .catalogs
        .into_iter()
        .find(|cat| cat.pos == 0)
    else {
        return;
    };
    let catalog_values: Vec<&str> = parsed_catalog
        .entries
        .iter()
        .map(|entry| entry.value.as_str())
        .collect();

    let is_root_index = catalog_values.iter().position(|&v| v == "IsRoot");
    let root_flags = vb_payload.and_then(|payload| parse_7c0b_is_root(payload, is_root_index));

    // Locate the root ASMPRODUCT record (preferring IsRoot, else the first ASMPRODUCT).
    let mut first_asm_idx: Option<usize> = None;
    let mut root_asm_idx: Option<usize> = None;
    let mut class_pairs: Vec<(Option<&str>, Option<&str>)> = Vec::with_capacity(raw_entities.len());

    for (ordinal, raw) in raw_entities.iter().enumerate() {
        let pair = decode_class_and_subtype(raw.def_body, &catalog_values);
        if pair.0 == Some("ASMPRODUCT") {
            if first_asm_idx.is_none() {
                first_asm_idx = Some(ordinal);
            }
            if root_asm_idx.is_none()
                && root_flags
                    .as_ref()
                    .and_then(|flags| flags.get(ordinal).copied())
                    .unwrap_or(false)
            {
                root_asm_idx = Some(ordinal);
            }
        }
        class_pairs.push(pair);
    }

    if let Some(asm_idx) = root_asm_idx.or(first_asm_idx) {
        let asm_rec = &raw_entities[asm_idx];
        let asm_sub = class_pairs[asm_idx].1;
        props.part_number = read_string_attr(asm_rec.value_body, &catalog_values, "_PartNumber")
            .or_else(|| read_string_attr(asm_rec.value_body, &catalog_values, "PartNumber"))
            .or_else(|| {
                asm_sub
                    .filter(|s| *s != "ASMPRODUCT")
                    .and_then(sanitize_string)
            });
        props.revision = read_string_attr(asm_rec.value_body, &catalog_values, "_Revision")
            .or_else(|| read_string_attr(asm_rec.value_body, &catalog_values, "Revision"));
        props.nomenclature = read_string_attr(asm_rec.value_body, &catalog_values, "_Nomenclature")
            .or_else(|| read_string_attr(asm_rec.value_body, &catalog_values, "Nomenclature"));
        props.definition = read_string_attr(asm_rec.value_body, &catalog_values, "_Definition")
            .or_else(|| read_string_attr(asm_rec.value_body, &catalog_values, "Definition"));
        props.source = read_string_attr(asm_rec.value_body, &catalog_values, "_Source")
            .or_else(|| read_string_attr(asm_rec.value_body, &catalog_values, "Source"))
            .and_then(|s| parse_source_kind(&s));
        props.description_ref =
            read_string_attr(asm_rec.value_body, &catalog_values, "_DescriptionRef").or_else(
                || read_string_attr(asm_rec.value_body, &catalog_values, "DescriptionRef"),
            );
        props.description_inst =
            read_string_attr(asm_rec.value_body, &catalog_values, "_DescriptionInst").or_else(
                || read_string_attr(asm_rec.value_body, &catalog_values, "DescriptionInst"),
            );
    }

    // Decode bounded custom user reference properties (literal parameter entities in CATProdCont).
    for (raw, (class_opt, subtype_opt)) in raw_entities.iter().zip(class_pairs.iter()) {
        if props.user_ref_properties.len() >= MAX_USER_PROPERTIES {
            break;
        }
        let (Some(class_name), Some(prop_name_raw)) = (*class_opt, *subtype_opt) else {
            continue;
        };
        if !is_user_literal_class(class_name) || prop_name_raw == class_name {
            continue;
        }
        let Some(prop_name) = sanitize_string(prop_name_raw) else {
            continue;
        };
        if let Some(val_str) =
            decode_literal_param_value(class_name, raw.value_body, &catalog_values)
        {
            if props.material.is_none() && prop_name.eq_ignore_ascii_case("material") {
                props.material = Some(val_str.clone());
            }
            if props.density_kg_m3.is_none() && prop_name.eq_ignore_ascii_case("density") {
                if let Ok(d) = val_str.parse::<f64>() {
                    if d.is_finite() && d > 0.0 {
                        props.density_kg_m3 = Some(d);
                    }
                }
            }
            props
                .user_ref_properties
                .entry(prop_name)
                .or_insert(val_str);
        }
    }
}

fn decode_matcont_stream(stream: &[u8], props: &mut CatiaProductProperties) {
    let Some((raw_entities, end_7c05)) = parse_7c05_run(stream) else {
        return;
    };
    let Some(pos_7c08) = locate_7c08_after(stream, end_7c05) else {
        return;
    };
    let Some(len_7c08) = pos_7c08
        .checked_add(2)
        .and_then(|off| View::u32_le_at(stream, off))
        .map(index_from_u32)
    else {
        return;
    };
    let Some(pos_after_7c08) = pos_7c08.checked_add(len_7c08) else {
        return;
    };
    let (_, cat_pos) = locate_7c0b_and_catalog(stream, pos_after_7c08);
    let Some(catalog_slice) = stream.get(cat_pos..) else {
        return;
    };
    let Some(parsed_catalog) = catalog::parse(catalog_slice)
        .catalogs
        .into_iter()
        .find(|cat| cat.pos == 0)
    else {
        return;
    };
    let catalog_values: Vec<&str> = parsed_catalog
        .entries
        .iter()
        .map(|entry| entry.value.as_str())
        .collect();

    for raw in &raw_entities {
        let (class_opt, subtype_opt) = decode_class_and_subtype(raw.def_body, &catalog_values);
        let Some(class_name) = class_opt else {
            continue;
        };
        if props.material.is_none()
            && matches!(
                class_name,
                "CATMatNewMaterial" | "CATMatMaterial" | "Material" | "CATMatFeature"
            )
        {
            let name = read_string_attr(raw.value_body, &catalog_values, "MMAlias")
                .or_else(|| read_string_attr(raw.value_body, &catalog_values, "_Name"))
                .or_else(|| {
                    subtype_opt
                        .filter(|s| *s != class_name)
                        .and_then(sanitize_string)
                });
            if let Some(mat_name) = name {
                props.material = Some(mat_name);
            }
        }
        if props.density_kg_m3.is_none()
            && (class_name.eq_ignore_ascii_case("density")
                || subtype_opt.is_some_and(|s| s.eq_ignore_ascii_case("density")))
        {
            if let Some(d) =
                decode_literal_f64(raw.value_body).filter(|v| v.is_finite() && *v > 0.0)
            {
                props.density_kg_m3 = Some(d);
            }
        }
    }
}

fn decode_density_from_container(stream: &[u8]) -> Option<f64> {
    let (raw_entities, end_7c05) = parse_7c05_run(stream)?;
    let pos_7c08 = locate_7c08_after(stream, end_7c05)?;
    let len_7c08 = index_from_u32(View::u32_le_at(stream, pos_7c08.checked_add(2)?)?);
    let pos_after_7c08 = pos_7c08.checked_add(len_7c08)?;
    let (_, cat_pos) = locate_7c0b_and_catalog(stream, pos_after_7c08);
    let catalog_slice = stream.get(cat_pos..)?;
    let parsed_catalog = catalog::parse(catalog_slice)
        .catalogs
        .into_iter()
        .find(|cat| cat.pos == 0)?;
    let catalog_values: Vec<&str> = parsed_catalog
        .entries
        .iter()
        .map(|entry| entry.value.as_str())
        .collect();

    for raw in &raw_entities {
        let (class_opt, subtype_opt) = decode_class_and_subtype(raw.def_body, &catalog_values);
        let is_density = class_opt.is_some_and(|c| c.eq_ignore_ascii_case("density"))
            || subtype_opt.is_some_and(|s| s.eq_ignore_ascii_case("density"));
        if !is_density {
            continue;
        }
        if let Some(v) = decode_literal_f64(raw.value_body).filter(|v| v.is_finite() && *v > 0.0) {
            return Some(v);
        }
    }
    None
}

fn locate_7c08_after(stream: &[u8], end_7c05: usize) -> Option<usize> {
    if stream.get(end_7c05..end_7c05.checked_add(2)?) == Some(&[0x7c, 0x08]) {
        return Some(end_7c05);
    }
    let next = end_7c05.checked_add(1)?;
    if stream.get(next..next.checked_add(2)?) == Some(&[0x7c, 0x08]) {
        return Some(next);
    }
    find_from(stream, &[0x7c, 0x08], end_7c05)
}

fn locate_7c0b_and_catalog(stream: &[u8], pos_after_7c08: usize) -> (Option<&[u8]>, usize) {
    let Some(header) = pos_after_7c08
        .checked_add(2)
        .and_then(|end| stream.get(pos_after_7c08..end))
    else {
        return (None, pos_after_7c08);
    };
    if header == [0x7c, 0x0b] {
        if let Some(declared_len) = pos_after_7c08
            .checked_add(2)
            .and_then(|off| View::u32_le_at(stream, off))
            .map(index_from_u32)
        {
            if let Some(term_pos) = pos_after_7c08.checked_add(declared_len) {
                if stream.get(term_pos) == Some(&0xfe) {
                    if let (Some(payload_start), Some(next_pos)) =
                        (pos_after_7c08.checked_add(6), term_pos.checked_add(1))
                    {
                        if let Some(payload) = stream.get(payload_start..term_pos) {
                            return (Some(payload), next_pos);
                        }
                    }
                }
            }
        }
    }
    (None, pos_after_7c08)
}

fn parse_7c0b_is_root(payload: &[u8], is_root_index: Option<usize>) -> Option<Vec<bool>> {
    let target = is_root_index?;
    let mut at = 0;
    let mut flags = Vec::new();
    while at < payload.len() {
        let (count_plus_1, next) = read_vb_int(payload, at)?;
        let prop_count = usize::try_from(count_plus_1.checked_sub(1)?).ok()?;
        at = next;
        let mut is_root = false;
        for _ in 0..prop_count {
            let (key_idx, after_key) = read_catalog_selector(payload, at)?;
            at = after_key;
            let (_, after_val) = skip_7c0b_value(payload, at)?;
            at = after_val;
            if key_idx == target {
                is_root = true;
            }
        }
        flags.push(is_root);
    }
    (at == payload.len()).then_some(flags)
}

fn decode_class_and_subtype<'a>(
    def_body: &[u8],
    catalog_values: &[&'a str],
) -> (Option<&'a str>, Option<&'a str>) {
    let Some((sel0, next)) = read_catalog_selector(def_body, 2) else {
        return (None, None);
    };
    let class_name = catalog_values.get(sel0).copied();
    let subtype_name = read_catalog_selector(def_body, next)
        .and_then(|(sel1, _)| catalog_values.get(sel1).copied());
    (class_name, subtype_name)
}

fn encode_catalog_tag(index: usize, buf: &mut [u8; 5]) -> Option<&[u8]> {
    if let Some(compact) = index.checked_add(0x34).and_then(|v| u8::try_from(v).ok()) {
        buf[0] = compact;
        return Some(&buf[..1]);
    }
    let one_based = u32::try_from(index.checked_add(1)?).ok()?;
    buf[0] = 0x32;
    buf[1] = (one_based & 0xff) as u8;
    buf[2] = ((one_based >> 8) & 0xff) as u8;
    buf[3] = ((one_based >> 16) & 0xff) as u8;
    buf[4] = ((one_based >> 24) & 0xff) as u8;
    Some(&buf[..5])
}

fn read_string_attr(value_body: &[u8], catalog_values: &[&str], attr_name: &str) -> Option<String> {
    let attr_idx = catalog_values.iter().position(|&v| v == attr_name)?;
    let mut tag_buf = [0_u8; 5];
    let tag = encode_catalog_tag(attr_idx, &mut tag_buf)?;
    let mut cursor = 0;
    while let Some(pos) = find_from(value_body, tag, cursor) {
        let after_tag = pos.checked_add(tag.len())?;
        // Attribute entries inside ASMPRODUCT 7C07 value blocks carry `e8 c0 12 37` or `e8 c1 12 37`
        // within a short window after the attribute tag, followed by a catalog selector.
        let win_end = after_tag.checked_add(16)?.min(value_body.len());
        let window = value_body.get(after_tag..win_end)?;
        if let Some(rel_sep) = find_from(window, &[0x12, 0x37], 0) {
            let sel_pos = after_tag.checked_add(rel_sep)?.checked_add(2)?;
            if value_body.get(sel_pos) != Some(&0xfe) {
                if let Some((val_idx, _)) = read_catalog_selector(value_body, sel_pos) {
                    if let Some(&raw) = catalog_values.get(val_idx) {
                        return sanitize_string(raw);
                    }
                }
            }
        }
        cursor = after_tag;
    }
    None
}

fn is_user_literal_class(class_name: &str) -> bool {
    matches!(
        class_name,
        "String"
            | "Real"
            | "Integer"
            | "Boolean"
            | "LENGTH"
            | "ANGLE"
            | "MASS"
            | "AREA"
            | "VOLUME"
            | "DENSITY"
    )
}

fn decode_literal_param_value(
    class_name: &str,
    value_body: &[u8],
    catalog_values: &[&str],
) -> Option<String> {
    match class_name {
        "String" => {
            // Tail pattern: `... 0x85 0x93 <flag> <type_sel> <val_sel> ...`
            let marker = find_from(value_body, &[0x85, 0x93], 0)?;
            let after_flag = marker.checked_add(3)?;
            let (_, after_type) = read_catalog_selector(value_body, after_flag)?;
            let (val_idx, _) = read_catalog_selector(value_body, after_type)?;
            let raw = *catalog_values.get(val_idx)?;
            sanitize_string(raw)
        }
        "Integer" => {
            let marker = find_from(value_body, &[0x85, 0x9d], 0)?;
            let after_flag = marker.checked_add(3)?;
            let (_, after_type) = read_catalog_selector(value_body, after_flag)?;
            let (raw_val, _) = read_vb_int(value_body, after_type)?;
            let value = raw_val.checked_sub(1)?;
            Some(value.to_string())
        }
        "Boolean" => {
            let marker = find_from(value_body, &[0x85], 0)?;
            let tail = value_body.get(marker..)?;
            if tail.contains(&0x82) {
                Some("true".to_owned())
            } else if tail.contains(&0x81) {
                Some("false".to_owned())
            } else {
                None
            }
        }
        _ => {
            let value = decode_literal_f64(value_body)?;
            if !value.is_finite() {
                return None;
            }
            Some(format_compact_f64(value))
        }
    }
}

fn decode_literal_f64(value_body: &[u8]) -> Option<f64> {
    if let Some(pos) = find_from(value_body, &[0xe6], 0) {
        let val = View::f64_le_at(value_body, pos.checked_add(1)?)?;
        if val.is_finite() {
            return Some(val);
        }
    }
    if value_body.contains(&0xe8) {
        return Some(0.0);
    }
    None
}

fn format_compact_f64(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let rounded = (value * 1_000_000.0).round() / 1_000_000.0;
    let s = format!("{rounded:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn push_unique_history(ordered: &mut Vec<String>, entry: String) {
    if ordered.len() < MAX_SAVE_HISTORY_ENTRIES && !ordered.contains(&entry) {
        ordered.push(entry);
    }
}

/// Extract chronological CATIA V5 release/save-version tuples from summary
/// metadata (`FirstStreamed`, `LastSaveVersion`, and `<Version>...<Release>...`
/// XML blocks).
fn decode_save_history(data: &[u8]) -> Vec<String> {
    let mut ordered = Vec::new();

    // 1. Prefer chronological order: FirstStreamed first, then any intermediate XML tuples, then LastSaveVersion.
    if let Some(first) = extract_named_version_xml(data, b"FirstStreamed") {
        push_unique_history(&mut ordered, first);
    }

    let mut cursor = 0;
    while ordered.len() < MAX_SAVE_HISTORY_ENTRIES {
        let Some(pos) = find_from(data, b"<Version>", cursor) else {
            break;
        };
        let end = pos
            .checked_add(256)
            .map_or(data.len(), |v| v.min(data.len()));
        if let Some(slice) = data.get(pos..end) {
            if let Some(tuple) = parse_version_xml_tuple(slice) {
                push_unique_history(&mut ordered, tuple);
            }
        }
        let Some(next) = pos.checked_add(9) else {
            break;
        };
        cursor = next;
    }

    if let Some(last) = extract_named_version_xml(data, b"LastSaveVersion") {
        // Ensure LastSaveVersion sits at the end when distinct from FirstStreamed.
        if let Some(existing_idx) = ordered.iter().position(|v| v == &last) {
            if ordered.len() > 1 && existing_idx != ordered.len() - 1 {
                let item = ordered.remove(existing_idx);
                ordered.push(item);
            }
        } else {
            push_unique_history(&mut ordered, last);
        }
    }

    ordered
}

fn extract_named_version_xml(data: &[u8], key: &[u8]) -> Option<String> {
    let pos = find_from(data, key, 0)?;
    let start = pos.checked_add(key.len())?;
    let end = start
        .checked_add(256)
        .map_or(data.len(), |v| v.min(data.len()));
    let window = data.get(start..end)?;
    let xml_rel = find_from(window, b"<Version>", 0)?;
    parse_version_xml_tuple(window.get(xml_rel..)?)
}

fn parse_version_xml_tuple(slice: &[u8]) -> Option<String> {
    let version = extract_xml_digits(slice, b"<Version>", b"/<Version>")?;
    let release = extract_xml_digits(slice, b"<Release>", b"/<Release>")?;
    let sp = extract_xml_digits(slice, b"<ServicePack>", b"/<ServicePack>");
    let hf = extract_xml_digits(slice, b"<HotFix>", b"/<HotFix>");
    let mut out = format!("V{version}R{release}");
    if let Some(sp_val) = sp {
        out.push_str(&format!("SP{sp_val}"));
    }
    if let Some(hf_val) = hf {
        out.push_str(&format!("HF{hf_val}"));
    }
    Some(out)
}

fn extract_xml_digits(slice: &[u8], open: &[u8], close: &[u8]) -> Option<u32> {
    let start = find_from(slice, open, 0)?.checked_add(open.len())?;
    let end_rel = find_from(slice.get(start..)?, close, 0)?;
    let digits = slice.get(start..start.checked_add(end_rel)?)?;
    let text = std::str::from_utf8(digits).ok()?.trim();
    text.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_catalog_entry(buf: &mut Vec<u8>, text: &str) {
        let bytes = text.as_bytes();
        if bytes.len() < 255 {
            buf.push(u8::try_from(bytes.len() + 1).expect("short entry"));
        } else {
            buf.push(0);
            buf.extend(u32::try_from(bytes.len()).expect("u32").to_le_bytes());
        }
        buf.extend_from_slice(bytes);
    }

    fn build_7c02_catalog(entries: &[&str]) -> Vec<u8> {
        let mut body = Vec::new();
        let count_plus_1 = entries.len() + 1;
        body.push(u8::try_from(0x80 + count_plus_1).expect("compact count"));
        for entry in entries {
            push_catalog_entry(&mut body, entry);
        }
        let total_len = u32::try_from(6 + body.len()).expect("u32");
        let mut out = vec![0x7c, 0x02];
        out.extend(total_len.to_le_bytes());
        out.extend(body);
        out
    }

    fn build_7c05_record(
        entity_id: u32,
        class_idx: usize,
        subtype_idx: usize,
        val_body: &[u8],
    ) -> Vec<u8> {
        let mut def_body = vec![0x00, 0x00];
        def_body.push(u8::try_from(class_idx + 0x34).expect("sel"));
        def_body.push(u8::try_from(subtype_idx + 0x34).expect("sel"));
        def_body.push(0xea);
        def_body.extend(entity_id.to_le_bytes());
        let def_len = u32::try_from(6 + def_body.len()).expect("u32");
        let mut def_frame = vec![0x7c, 0x06];
        def_frame.extend(def_len.to_le_bytes());
        def_frame.extend(def_body);

        let val_len = u32::try_from(6 + val_body.len()).expect("u32");
        let mut val_frame = vec![0x7c, 0x07];
        val_frame.extend(val_len.to_le_bytes());
        val_frame.extend_from_slice(val_body);

        let total_len = u32::try_from(7 + def_frame.len() + val_frame.len()).expect("u32");
        let mut rec = vec![0x7c, 0x05];
        rec.extend(total_len.to_le_bytes());
        rec.push(0x00);
        rec.extend(def_frame);
        rec.extend(val_frame);
        rec
    }

    #[test]
    fn decodes_synthetic_prodcont_standard_and_user_properties() {
        let catalog_entries = [
            "CATCatalogManager", // 0
            "catalogManager",    // 1
            "catalogLinks",      // 2
            "",                  // 3
            "ASMPRODUCT",        // 4
            "PART-100",          // 5
            "_PartNumber",       // 6
            "_Revision",         // 7
            "REV-B",             // 8
            "_Nomenclature",     // 9
            "BRACKET",           // 10
            "_Definition",       // 11
            "SHEET_METAL",       // 12
            "_Source",           // 13
            "Bought",            // 14
            "_DescriptionRef",   // 15
            "Mounting clip",     // 16
            "String",            // 17
            "Material",          // 18
            "STEEL-304",         // 19
            "Real",              // 20
            "Density",           // 21
        ];
        // Build ASMPRODUCT 7C07 value payload with `<attr_sel> e2 c0 e8 c0 12 37 <val_sel> fe`
        let mut asm_val = Vec::new();
        for (attr, val) in [
            (6usize, 5usize),
            (7, 8),
            (9, 10),
            (11, 12),
            (13, 14),
            (15, 16),
        ] {
            asm_val.push(u8::try_from(attr + 0x34).expect("sel"));
            asm_val.extend([0xe2, 0xc0, 0xe8, 0xc0, 0x12, 0x37]);
            asm_val.push(u8::try_from(val + 0x34).expect("sel"));
            asm_val.push(0xfe);
        }

        // String user property: Material = "STEEL-304"
        let mat_val = [0xfe, 0x85, 0x93, 0x82, 17 + 0x34, 19 + 0x34, 0x81, 0x49];
        // Real user property: Density = 7850.0
        let mut dens_val = vec![0xfe, 0x85, 0x88, 0x82, 20 + 0x34, 0xe6];
        dens_val.extend(7850.0_f64.to_le_bytes());
        dens_val.extend([0x81, 0x49]);

        let mut stream = Vec::new();
        stream.extend(build_7c05_record(1, 4, 5, &asm_val));
        stream.extend(build_7c05_record(2, 17, 18, &mat_val));
        stream.extend(build_7c05_record(3, 20, 21, &dens_val));
        stream.extend([0x7c, 0x08, 6, 0, 0, 0]);
        stream.extend(build_7c02_catalog(&catalog_entries));

        let mut props = CatiaProductProperties::default();
        decode_prodcont_stream(&stream, &mut props);

        assert_eq!(props.part_number.as_deref(), Some("PART-100"));
        assert_eq!(props.revision.as_deref(), Some("REV-B"));
        assert_eq!(props.nomenclature.as_deref(), Some("BRACKET"));
        assert_eq!(props.definition.as_deref(), Some("SHEET_METAL"));
        assert_eq!(props.source, Some(CatiaProductSource::Bought));
        assert_eq!(props.description_ref.as_deref(), Some("Mounting clip"));
        assert_eq!(props.material.as_deref(), Some("STEEL-304"));
        assert_eq!(props.density_kg_m3, Some(7850.0));
        assert_eq!(
            props
                .user_ref_properties
                .get("Material")
                .map(String::as_str),
            Some("STEEL-304")
        );
    }

    #[test]
    fn decodes_chronological_save_history_tuples() {
        let sample = concat!(
            "V5_CFV2\0",
            "CATSummaryInformation",
            "LastSaveVersion",
            "<Version>5/<Version><Release>32/<Release><ServicePack>3/<ServicePack><BuildDate>03-08-2023.10.30/<BuildDate><HotFix>13/<HotFix>",
            "FirstStreamed",
            "<Version>5/<Version><Release>28/<Release><ServicePack>0/<ServicePack><BuildDate>11-29-2017.20.00/<BuildDate><HotFix>0/<HotFix>"
        );
        let props = decode_v5_product_properties(sample.as_bytes()).expect("decode summary");
        assert_eq!(props.save_history, vec!["V5R28SP0HF0", "V5R32SP3HF13"]);
    }

    #[test]
    fn rejects_non_v5_magic_and_truncates_oversized_strings() {
        assert!(decode_v5_product_properties(b"NOT_CATIA").is_none());
        let huge = "A".repeat(MAX_PROPERTY_STRING_BYTES + 128);
        let bounded = sanitize_string(&huge).expect("bounded");
        assert_eq!(bounded.len(), MAX_PROPERTY_STRING_BYTES);
    }
}
