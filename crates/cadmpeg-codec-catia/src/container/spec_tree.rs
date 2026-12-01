// SPDX-License-Identifier: Apache-2.0
// Clean-room CATIA V5 CATPrtCont specification-tree extractor and CadIr
// feature/history population.
//! Chronological `CATPrtCont` specification-tree summary and neutral `CadIr`
//! feature/container population.

use std::collections::{BTreeMap, HashSet};

use cadmpeg_core::text::NonBlankString;
use cadmpeg_ir::features::evaluation::FeatureEvaluation;
use cadmpeg_ir::features::selections::DistinctMembers;
use cadmpeg_ir::features::tree::{FeatureTreeNodeRole, TreeChildren};
use cadmpeg_ir::features::{
    Feature, FeatureContent, FeatureDefinition, FeatureId, FeatureOperation, UnresolvedFamily,
};
use cadmpeg_ir::CadIr;

use super::body_metadata::{declared_outer_stream_bytes, parse_prtcont_index, PrtContEntity};
use super::{outer_container_declarations, parse_outer_stream_directory, OUTER_MAGIC};

/// Maximum number of specification-tree nodes materialized in one summary.
const MAX_SPEC_TREE_NODES: usize = 16_384;

/// Maximum number of top feature class labels retained in [`CatiaFeatureTreeSummary::top_feature_classes`].
const MAX_TOP_FEATURE_CLASSES: usize = 12;

/// Semantic classification of a `CATPrtCont` specification-tree entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatiaFeatureKind {
    /// Part Design solid body container (`MechanicalTool`).
    ContainerPartBody,
    /// Hybrid body container (`HybridBody`).
    ContainerHybridBody,
    /// Wireframe/surface geometrical set (`GSMTool`, `Open_body`).
    ContainerGeometricalSet,
    /// Extruded solid addition (`Pad`).
    Pad,
    /// Extruded solid subtraction (`Pocket`).
    Pocket,
    /// Drilled/counterbored/threaded hole (`Hole`).
    Hole,
    /// Revolved solid addition (`Shaft`).
    Shaft,
    /// Revolved solid subtraction (`Groove`).
    Groove,
    /// Edge/face/tritangent fillet (`EdgeFillet`, `FaceFillet`, `TritangentFillet`).
    EdgeFillet,
    /// Chamfer treatment (`Chamfer`).
    Chamfer,
    /// Draft angle treatment (`Draft`).
    Draft,
    /// Rectangular pattern (`RectPattern`).
    RectPattern,
    /// Circular pattern (`CircPattern`).
    CircPattern,
    /// User-defined pattern (`UserPattern`).
    UserPattern,
    /// Mirror transformation (`Mirror`).
    Mirror,
    /// Boolean operation (`Assemble`, `Add`, `Remove`, `Intersect`, `UnionTrim`, `RemoveLump`).
    BooleanOp,
    /// Surface thickening operation (`ThickSurface`).
    ThickSurface,
    /// Generative Shape Design surface/wireframe operation (`GSMExtrude`, `GSMSplit`, `GSMTrim`, `GSMOffset`, `GSMJoin`, etc.).
    SurfaceOp,
    /// 2D sketch container (`Sketch`).
    Sketch,
    /// Reference datum plane (`Plane`, `GSMPlane*`).
    DatumPlane,
    /// Coordinate axis system (`AxisSystem`).
    AxisSystem,
    /// Knowledgeware relation (`Formula`, `Rule`, `Check`, `DesignTable`).
    Formula,
    /// Named design parameter (`LENGTH`, `ANGLE`, `Real`, `Integer`, `Boolean`, `String`, etc.).
    Parameter,
    /// Isolated dumb B-Rep solid (`Solid`, `DatumSolid`, `SolidM`).
    IsolatedSolid,
    /// Recognized modeling/GSD feature class whose exact family is not explicitly mapped.
    Unknown,
}

impl CatiaFeatureKind {
    /// Returns `true` when this node represents an explicit parametric modeling operation
    /// (beyond isolated dumb solids and structural containers).
    #[must_use]
    pub const fn is_parametric_modeling_op(self) -> bool {
        matches!(
            self,
            Self::Pad
                | Self::Pocket
                | Self::Hole
                | Self::Shaft
                | Self::Groove
                | Self::EdgeFillet
                | Self::Chamfer
                | Self::Draft
                | Self::RectPattern
                | Self::CircPattern
                | Self::UserPattern
                | Self::Mirror
                | Self::BooleanOp
                | Self::ThickSurface
                | Self::SurfaceOp
                | Self::Sketch
                | Self::Unknown
        )
    }

    /// Stable lowercase classification key for provenance properties.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContainerPartBody => "container_part_body",
            Self::ContainerHybridBody => "container_hybrid_body",
            Self::ContainerGeometricalSet => "container_geometrical_set",
            Self::Pad => "pad",
            Self::Pocket => "pocket",
            Self::Hole => "hole",
            Self::Shaft => "shaft",
            Self::Groove => "groove",
            Self::EdgeFillet => "edge_fillet",
            Self::Chamfer => "chamfer",
            Self::Draft => "draft",
            Self::RectPattern => "rect_pattern",
            Self::CircPattern => "circ_pattern",
            Self::UserPattern => "user_pattern",
            Self::Mirror => "mirror",
            Self::BooleanOp => "boolean_op",
            Self::ThickSurface => "thick_surface",
            Self::SurfaceOp => "surface_op",
            Self::Sketch => "sketch",
            Self::DatumPlane => "datum_plane",
            Self::AxisSystem => "axis_system",
            Self::Formula => "formula",
            Self::Parameter => "parameter",
            Self::IsolatedSolid => "isolated_solid",
            Self::Unknown => "unknown",
        }
    }
}

/// One chronological container or feature node decoded from `CATPrtCont`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatiaSpecTreeNode {
    /// 0-based chronological entity ordinal inside `CATPrtCont`.
    pub ordinal: usize,
    /// `CATPrtCont` entity identity.
    pub entity_id: u32,
    /// Semantic classification of this specification-tree node.
    pub kind: CatiaFeatureKind,
    /// Raw CATIA class name from the `7C02` catalog (e.g. `"Pad"`, `"Hole"`, `"GSMTrim"`).
    pub class_name: String,
    /// Optional raw subtype name from `7C06`.
    pub subtype_name: Option<String>,
    /// Display name from `MMAlias` or non-generic subtype, when present.
    pub name: Option<String>,
    /// Explicit `VPGlobal` visibility (`Some(true)` = shown, `Some(false)` = `NoShow`), if set.
    pub visible: Option<bool>,
    /// Explicit `7C0B` RGBA color override, if set.
    pub color_rgba: Option<[u8; 4]>,
}

/// Compact summary and ordered node list of a `.CATPart`'s `CATPrtCont` specification tree.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CatiaFeatureTreeSummary {
    /// True when the part contains parametric modeling features beyond dumb isolated solids.
    pub has_history: bool,
    /// Total count of recognized and unresolved modeling feature nodes.
    pub total_features: u32,
    /// Number of `Sketch` nodes.
    pub sketch_count: u32,
    /// Number of `Pad` and `Shaft` nodes.
    pub pad_count: u32,
    /// Number of `Pocket` and `Groove` nodes.
    pub pocket_count: u32,
    /// Number of `Hole` nodes.
    pub hole_count: u32,
    /// Number of fillet nodes (`EdgeFillet`, `FaceFillet`, `TritangentFillet`).
    pub fillet_count: u32,
    /// Number of `Chamfer` nodes.
    pub chamfer_count: u32,
    /// Number of pattern and mirror nodes (`RectPattern`, `CircPattern`, `UserPattern`, `Mirror`).
    pub pattern_count: u32,
    /// Number of generative surface/wireframe operation nodes (`GSM*`, `ThickSurface`).
    pub surface_op_count: u32,
    /// Number of named `Parameter` nodes.
    pub parameter_count: u32,
    /// Number of `Formula` / relation nodes.
    pub formula_count: u32,
    /// Most frequent modeling feature class names observed (bounded and deterministically sorted).
    pub top_feature_classes: Vec<String>,
    /// Chronological container, modeling feature, datum, and relation nodes (bounded).
    pub nodes: Vec<CatiaSpecTreeNode>,
}

/// Decode a compact specification-tree summary and ordered feature node list from
/// a `V5_CFV2` `.CATPart` image.
///
/// Shares the bounded `CATPrtCont` `7C05`/`7C08`/`7C0B`/`7C02` parser with
/// [`super::body_metadata`]. Returns `None` when no `CATPrtCont` stream is present
/// or the stream cannot be parsed cleanly.
#[must_use]
pub fn decode_v5_spec_tree_summary(data: &[u8]) -> Option<CatiaFeatureTreeSummary> {
    if !data.starts_with(OUTER_MAGIC) {
        return None;
    }
    let outer = parse_outer_stream_directory(data);
    let declarations = outer
        .as_ref()
        .map(|dir| outer_container_declarations(data, dir))
        .unwrap_or_default();
    let prt_bytes = declared_outer_stream_bytes(data, outer.as_ref(), &declarations, "CATPrtCont")?;
    let prt_index = parse_prtcont_index(&prt_bytes)?;
    Some(summarize_entities(&prt_index.entities_ordered))
}

/// Populate `ir.model.features` with chronological container and modeling feature
/// records decoded from `CATPrtCont`, preserving any existing features already
/// transferred by the codec.
///
/// Unrecognized modeling feature classes are emitted explicitly as
/// [`FeatureOperation::Unresolved`] with their native `source_tag` and
/// `source_properties` intact rather than guessed or silently dropped.
///
/// Returns the number of new `Feature` records appended to `ir.model.features`.
pub fn populate_cad_ir_spec_tree(data: &[u8], ir: &mut CadIr) -> usize {
    let Some(summary) = decode_v5_spec_tree_summary(data) else {
        return 0;
    };
    populate_ir_from_summary(&summary, ir)
}

fn populate_ir_from_summary(summary: &CatiaFeatureTreeSummary, ir: &mut CadIr) -> usize {
    let existing_ids: HashSet<String> = ir
        .model
        .features
        .iter()
        .map(|feature| feature.id.as_str().to_owned())
        .collect();
    let base_ordinal = ir
        .model
        .features
        .iter()
        .map(|f| f.ordinal)
        .max()
        .map_or(0, |m| m.checked_add(1).unwrap_or(m));

    let mut inserted = 0usize;
    for node in &summary.nodes {
        // Keep parameters as lightweight counts unless explicitly modeled as features.
        if node.kind == CatiaFeatureKind::Parameter {
            continue;
        }
        let raw_id = format!(
            "catia:spec-tree:feature#{}:{}",
            node.entity_id, node.ordinal
        );
        if existing_ids.contains(&raw_id) {
            continue;
        }
        let Ok(feature_id) = FeatureId::mint(raw_id) else {
            continue;
        };
        let operation = feature_operation_for_node(node.kind);
        let mut source_properties = BTreeMap::new();
        insert_non_blank(&mut source_properties, "catia_class", &node.class_name);
        insert_non_blank(&mut source_properties, "catia_kind", node.kind.as_str());
        insert_non_blank(
            &mut source_properties,
            "entity_id",
            &node.entity_id.to_string(),
        );
        if let Some(sub) = node.subtype_name.as_deref().filter(|s| !s.is_empty()) {
            insert_non_blank(&mut source_properties, "catia_subtype", sub);
        }
        if let Some(vis) = node.visible {
            insert_non_blank(
                &mut source_properties,
                "visible",
                if vis { "true" } else { "false" },
            );
        }
        if let Some([r, g, b, a]) = node.color_rgba {
            insert_non_blank(
                &mut source_properties,
                "color_rgba",
                &format!("{r},{g},{b},{a}"),
            );
        }

        let Some(ordinal) = base_ordinal.checked_add(u64::try_from(node.ordinal).unwrap_or(0))
        else {
            continue;
        };
        ir.model.features.push(Feature {
            product_definition: None,
            id: feature_id,
            ordinal,
            name: node.name.clone(),
            suppressed: None,
            dependencies: DistinctMembers::default(),
            source_properties,
            source_tag: Some(node.class_name.clone()),
            source_text: None,
            source_content: FeatureContent::default(),
            evaluation: FeatureEvaluation::from_definition(FeatureDefinition::Operation(operation)),
            native_ref: Some(format!("catia:prtcont:entity#{}", node.entity_id)),
        });
        inserted += 1;
    }
    inserted
}

fn insert_non_blank(map: &mut BTreeMap<NonBlankString, String>, key: &str, value: &str) {
    if let Some(k) = NonBlankString::new(key) {
        map.insert(k, value.to_owned());
    }
}

fn feature_operation_for_node(kind: CatiaFeatureKind) -> FeatureOperation {
    match kind {
        CatiaFeatureKind::ContainerPartBody | CatiaFeatureKind::ContainerHybridBody => {
            FeatureOperation::TreeNode {
                role: FeatureTreeNodeRole::SolidBodies,
                children: TreeChildren::default(),
            }
        }
        CatiaFeatureKind::ContainerGeometricalSet => FeatureOperation::TreeNode {
            role: FeatureTreeNodeRole::SurfaceBodies,
            children: TreeChildren::default(),
        },
        CatiaFeatureKind::Formula => FeatureOperation::TreeNode {
            role: FeatureTreeNodeRole::Equations,
            children: TreeChildren::default(),
        },
        CatiaFeatureKind::Pad | CatiaFeatureKind::Pocket => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Extrude,
        },
        CatiaFeatureKind::Shaft | CatiaFeatureKind::Groove => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Revolve,
        },
        CatiaFeatureKind::EdgeFillet => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Fillet,
        },
        CatiaFeatureKind::Draft => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Draft,
        },
        CatiaFeatureKind::BooleanOp => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Combine,
        },
        CatiaFeatureKind::DatumPlane => FeatureOperation::Unresolved {
            family: UnresolvedFamily::DatumPlane,
        },
        CatiaFeatureKind::AxisSystem => FeatureOperation::Unresolved {
            family: UnresolvedFamily::DatumCoordinateSystem,
        },
        CatiaFeatureKind::SurfaceOp | CatiaFeatureKind::ThickSurface => {
            FeatureOperation::Unresolved {
                family: UnresolvedFamily::FreeformSurface,
            }
        }
        CatiaFeatureKind::Hole
        | CatiaFeatureKind::Chamfer
        | CatiaFeatureKind::RectPattern
        | CatiaFeatureKind::CircPattern
        | CatiaFeatureKind::UserPattern
        | CatiaFeatureKind::Mirror
        | CatiaFeatureKind::Sketch
        | CatiaFeatureKind::Parameter
        | CatiaFeatureKind::IsolatedSolid
        | CatiaFeatureKind::Unknown => FeatureOperation::Unresolved {
            family: UnresolvedFamily::Brep,
        },
    }
}

fn inc_u32(counter: &mut u32) {
    if let Some(next) = counter.checked_add(1) {
        *counter = next;
    }
}

fn summarize_entities(entities: &[PrtContEntity]) -> CatiaFeatureTreeSummary {
    let mut summary = CatiaFeatureTreeSummary::default();
    let mut class_counts: BTreeMap<String, u32> = BTreeMap::new();

    for entity in entities {
        let Some(class_name) = entity.class_name.as_deref() else {
            continue;
        };
        let Some(kind) = classify_prtcont_class(class_name) else {
            continue;
        };

        match kind {
            CatiaFeatureKind::Sketch => {
                inc_u32(&mut summary.sketch_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Pad | CatiaFeatureKind::Shaft => {
                inc_u32(&mut summary.pad_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Pocket | CatiaFeatureKind::Groove => {
                inc_u32(&mut summary.pocket_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Hole => {
                inc_u32(&mut summary.hole_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::EdgeFillet => {
                inc_u32(&mut summary.fillet_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Chamfer => {
                inc_u32(&mut summary.chamfer_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::RectPattern
            | CatiaFeatureKind::CircPattern
            | CatiaFeatureKind::UserPattern
            | CatiaFeatureKind::Mirror => {
                inc_u32(&mut summary.pattern_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::SurfaceOp | CatiaFeatureKind::ThickSurface => {
                inc_u32(&mut summary.surface_op_count);
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Draft | CatiaFeatureKind::BooleanOp | CatiaFeatureKind::Unknown => {
                inc_u32(&mut summary.total_features);
                inc_u32(class_counts.entry(class_name.to_owned()).or_insert(0));
            }
            CatiaFeatureKind::Parameter => {
                inc_u32(&mut summary.parameter_count);
            }
            CatiaFeatureKind::Formula => {
                inc_u32(&mut summary.formula_count);
            }
            CatiaFeatureKind::ContainerPartBody
            | CatiaFeatureKind::ContainerHybridBody
            | CatiaFeatureKind::ContainerGeometricalSet
            | CatiaFeatureKind::DatumPlane
            | CatiaFeatureKind::AxisSystem
            | CatiaFeatureKind::IsolatedSolid => {}
        }

        if kind.is_parametric_modeling_op() {
            summary.has_history = true;
        }

        if summary.nodes.len() < MAX_SPEC_TREE_NODES {
            let name = entity.alias.clone().or_else(|| {
                entity
                    .subtype_name
                    .as_deref()
                    .filter(|s| !s.is_empty() && *s != class_name)
                    .map(str::to_owned)
            });
            summary.nodes.push(CatiaSpecTreeNode {
                ordinal: entity.ordinal,
                entity_id: entity.entity_id,
                kind,
                class_name: class_name.to_owned(),
                subtype_name: entity.subtype_name.clone(),
                name,
                visible: entity.vp_global_visible,
                color_rgba: entity.vp_color_rgba,
            });
        }
    }

    let mut ranked: Vec<(String, u32)> = class_counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    summary.top_feature_classes = ranked
        .into_iter()
        .take(MAX_TOP_FEATURE_CLASSES)
        .map(|(cls, _)| cls)
        .collect();

    summary
}

/// Classify a `CATPrtCont` `7C02` entity class name into a specification-tree node kind,
/// returning `None` for internal housekeeping/plumbing records (e.g. `CATCatalogManager`,
/// `MechanicalPart`, `Limit`, `Profile`, `2DLine`, etc.).
fn classify_prtcont_class(class_name: &str) -> Option<CatiaFeatureKind> {
    match class_name {
        "MechanicalTool" => Some(CatiaFeatureKind::ContainerPartBody),
        "HybridBody" => Some(CatiaFeatureKind::ContainerHybridBody),
        "GSMTool" | "Open_body" => Some(CatiaFeatureKind::ContainerGeometricalSet),
        "Pad" | "DraftedFilletPad" | "MultiPad" => Some(CatiaFeatureKind::Pad),
        "Pocket" | "DraftedFilletPocket" | "MultiPocket" => Some(CatiaFeatureKind::Pocket),
        "Hole" | "NewHole" => Some(CatiaFeatureKind::Hole),
        "Shaft" => Some(CatiaFeatureKind::Shaft),
        "Groove" => Some(CatiaFeatureKind::Groove),
        "EdgeFillet" | "ConstRadEdgeFillet" | "VarRadEdgeFillet" | "FaceFillet"
        | "TritangentFillet" | "Fillet" | "AutoFillet" => Some(CatiaFeatureKind::EdgeFillet),
        "Chamfer" => Some(CatiaFeatureKind::Chamfer),
        "Draft" | "VarDraft" | "ReflectLineDraft" | "AutoDraft" => Some(CatiaFeatureKind::Draft),
        "RectPattern" => Some(CatiaFeatureKind::RectPattern),
        "CircPattern" => Some(CatiaFeatureKind::CircPattern),
        "UserPattern" => Some(CatiaFeatureKind::UserPattern),
        "Mirror" | "Symmetry" => Some(CatiaFeatureKind::Mirror),
        "Assemble" | "Add" | "Remove" | "Intersect" | "UnionTrim" | "RemoveLump" | "Trim"
        | "Split" | "SewSurface" | "CloseSurface" | "Shell" | "Thickness" | "Rib" | "Slot"
        | "Loft" | "RemovedLoft" | "Stiffener" | "SolidCombine" | "MultiSectionSolid" => {
            if matches!(
                class_name,
                "Assemble" | "Add" | "Remove" | "Intersect" | "UnionTrim" | "RemoveLump"
            ) {
                Some(CatiaFeatureKind::BooleanOp)
            } else {
                Some(CatiaFeatureKind::Unknown)
            }
        }
        "ThickSurface" => Some(CatiaFeatureKind::ThickSurface),
        "GSMExtrude" | "GSMSplit" | "GSMTrim" | "GSMOffset" | "GSMJoin" | "GSMAssemble"
        | "GSMFill" | "GSMBlend" | "GSMSweep" | "GSMSweepUnspec" | "GSMSweepSegment"
        | "GSMSweepCircle" | "GSMSweepConic" | "GSMLoft" | "GSMRevol" | "GSMExtract"
        | "GSMMultiExtract" | "GSMHeal" | "GSMProject" | "GSMIntersect" | "GSMBoundary"
        | "GSMSymmetry" | "GSMTranslate" | "GSMRotate" | "GSMScaling" | "GSMAffinity"
        | "GSMCombine" | "GSMExtrapol" | "GSMBiDimFillet" | "GSMFillet" | "GSMCorner"
        | "GSMReflect" | "GSMInverse" | "GSMLaw" | "GSMCylinder" | "GSMSphere" => {
            Some(CatiaFeatureKind::SurfaceOp)
        }
        "Sketch" | "Sketcher" => Some(CatiaFeatureKind::Sketch),
        "Plane" | "GSMPlane" | "GSMPlaneOffset" | "GSMPlaneEquation" | "GSMPlane3Points"
        | "GSMPlaneNormal" | "GSMPlaneTangent" | "GSMPlaneAngle" | "GSMPlaneMean"
        | "GSMPlaneBetween" | "GSMPlane2Lines" | "GSMPlane1Line1Pt" | "GSMPlane1Curve" => {
            Some(CatiaFeatureKind::DatumPlane)
        }
        "AxisSystem" | "CATAxisSystem" => Some(CatiaFeatureKind::AxisSystem),
        "Formula" | "Rule" | "Check" | "DesignTable" | "CKEFormula" => {
            Some(CatiaFeatureKind::Formula)
        }
        "LENGTH" | "ANGLE" | "Real" | "Integer" | "Boolean" | "String" | "MASS" | "VOLUME"
        | "AREA" | "DENSITY" | "TIME" | "SPEED" => Some(CatiaFeatureKind::Parameter),
        "Solid" | "DatumSolid" | "SolidM" => Some(CatiaFeatureKind::IsolatedSolid),
        // Preserve unrecognized Part Design / GSM modeling features explicitly as Unknown
        // instead of silently dropping or misclassifying them.
        other
            if (other.starts_with("GSM") && !is_gsm_housekeeping(other))
                || other.starts_with("Prt")
                || other.ends_with("Feature") =>
        {
            Some(CatiaFeatureKind::Unknown)
        }
        _ => None,
    }
}

fn is_gsm_housekeeping(class_name: &str) -> bool {
    matches!(
        class_name,
        "GSMGeom"
            | "GSMZeroDim"
            | "GSMMonoDim"
            | "GSMBiDim"
            | "GSMPoint"
            | "GSMPointCoord"
            | "GSMPointOnCurve"
            | "GSMPointOnPlane"
            | "GSMPointOnSurface"
            | "GSMPointCenter"
            | "GSMPointBetween"
            | "GSMLine"
            | "GSMLinePtPt"
            | "GSMLinePtDir"
            | "GSMLineAngle"
            | "GSMLineNormal"
            | "GSMLineTangent"
            | "GSMLineBisecting"
            | "GSMDirection"
            | "GSMCircle"
            | "GSMCircleCtrRad"
            | "GSMCircle3Points"
            | "GSMCurve"
            | "GSMSpline"
            | "GSMConnect"
            | "GSMConic"
            | "GSMHelix"
            | "GSMGridSet"
            | "GSMGridSubset"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_entity(ordinal: usize, id: u32, class: &str, name: Option<&str>) -> PrtContEntity {
        PrtContEntity {
            ordinal,
            entity_id: id,
            class_name: Some(class.to_owned()),
            subtype_name: name.map(str::to_owned),
            alias: name.map(str::to_owned),
            vp_global_visible: Some(true),
            vp_color_rgba: None,
        }
    }

    #[test]
    fn summarizes_parametric_history_and_populates_cad_ir() {
        let entities = vec![
            mk_entity(0, 1, "MechanicalTool", Some("PartBody")),
            mk_entity(1, 2, "Sketch", Some("Sketch.1")),
            mk_entity(2, 3, "Pad", Some("Pad.1")),
            mk_entity(3, 4, "Pocket", Some("Pocket.1")),
            mk_entity(4, 5, "Hole", Some("Hole.1")),
            mk_entity(5, 6, "EdgeFillet", Some("EdgeFillet.1")),
            mk_entity(6, 7, "Chamfer", Some("Chamfer.1")),
            mk_entity(7, 8, "RectPattern", Some("RectPattern.1")),
            mk_entity(8, 9, "GSMTrim", Some("Trim.1")),
            mk_entity(9, 10, "Formula", Some("Formula.1")),
            mk_entity(10, 11, "LENGTH", Some("WallThickness")),
            mk_entity(11, 12, "PrtCustomUnknown", Some("CustomOp.1")),
        ];

        let summary = summarize_entities(&entities);
        assert!(summary.has_history);
        assert_eq!(summary.sketch_count, 1);
        assert_eq!(summary.pad_count, 1);
        assert_eq!(summary.pocket_count, 1);
        assert_eq!(summary.hole_count, 1);
        assert_eq!(summary.fillet_count, 1);
        assert_eq!(summary.chamfer_count, 1);
        assert_eq!(summary.pattern_count, 1);
        assert_eq!(summary.surface_op_count, 1);
        assert_eq!(summary.formula_count, 1);
        assert_eq!(summary.parameter_count, 1);
        assert_eq!(summary.total_features, 9);

        // Unrecognized feature class must be preserved explicitly as Unknown / UnresolvedFamily.
        let unknown_node = summary
            .nodes
            .iter()
            .find(|n| n.class_name == "PrtCustomUnknown")
            .expect("unknown feature preserved");
        assert_eq!(unknown_node.kind, CatiaFeatureKind::Unknown);

        let mut ir = CadIr::empty();
        let inserted = populate_ir_from_summary(&summary, &mut ir);
        assert_eq!(inserted, 11); // all nodes except Parameter
        assert!(ir.model.features.iter().any(|f| {
            f.source_tag.as_deref() == Some("PrtCustomUnknown")
                && matches!(
                    f.evaluation.definition(),
                    FeatureDefinition::Operation(FeatureOperation::Unresolved {
                        family: UnresolvedFamily::Brep
                    })
                )
        }));
    }

    #[test]
    fn dumb_isolated_solid_reports_has_history_false() {
        let entities = vec![
            mk_entity(0, 1, "MechanicalTool", Some("PartBody")),
            mk_entity(1, 2, "Solid", Some("Solid.1")),
        ];
        let summary = summarize_entities(&entities);
        assert!(!summary.has_history);
        assert_eq!(summary.total_features, 0);
    }
}
