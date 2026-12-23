use super::{
    CheckpointHead, EncoderTask,
    absolute::{hidden_states_head, omit},
};
use crate::Roles;
use anyhow::{Result, ensure};
use nxrt_mobius::models::encoder::{
    ClassificationHead, ClassificationTask, ClassifierActivation, EncoderHead,
    SequenceClassificationHead,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn label_count(
    declared: Option<usize>,
    id_to_label: Option<&BTreeMap<usize, String>>,
    label_to_id: Option<&BTreeMap<String, usize>>,
) -> Result<usize> {
    let labels = declared
        .or_else(|| id_to_label.map(BTreeMap::len))
        .or_else(|| label_to_id.map(BTreeMap::len))
        .unwrap_or(2);
    ensure!(
        labels > 0 && i64::try_from(labels).is_ok(),
        "num_labels={labels} must be positive and fit ONNX Int64; restore the original classifier label count"
    );
    if let Some(map) = id_to_label {
        ensure!(
            map.keys().copied().eq(0..labels)
                && map.values().collect::<BTreeSet<_>>().len() == labels,
            "id2label must assign one unique name to each index from 0 to {}; restore the original classifier labels",
            labels - 1
        );
    }
    if let Some(map) = label_to_id {
        ensure!(
            map.values()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(0..labels)
                && map.len() == labels
                && id_to_label.is_none_or(|reverse| map
                    .iter()
                    .all(|(label, id)| reverse.get(id) == Some(label))),
            "label2id must be a one-to-one mapping consistent with num_labels and id2label; restore the original classifier labels"
        );
    }
    Ok(labels)
}

pub(super) fn task_labels(
    head: CheckpointHead,
    declared: Option<usize>,
    id_to_label: Option<&BTreeMap<usize, String>>,
    label_to_id: Option<&BTreeMap<String, usize>>,
) -> Result<Option<usize>> {
    match head {
        CheckpointHead::SequenceClassification | CheckpointHead::TokenClassification => {
            label_count(declared, id_to_label, label_to_id).map(Some)
        }
        CheckpointHead::QuestionAnswering => {
            let labels = label_count(declared, id_to_label, label_to_id)?;
            ensure!(
                labels == 2,
                "extractive question answering requires two output rows (start/end), got num_labels={labels}; restore the original span head config"
            );
            Ok(None)
        }
        CheckpointHead::Base | CheckpointHead::MaskedLanguage => Ok(None),
    }
}

pub(super) fn span_prediction(
    roles: &mut Roles<'_>,
    hidden: usize,
    task: EncoderTask,
) -> Result<EncoderHead> {
    if task == EncoderTask::QuestionAnswering {
        return Ok(EncoderHead::Classification(Box::new(ClassificationHead {
            task: ClassificationTask::Span,
            transform: None,
            output: roles.linear("qa_outputs", 2, hidden, true)?,
        })));
    }
    omit(roles, "qa_outputs.weight", &[2, hidden])?;
    omit(roles, "qa_outputs.bias", &[2])?;
    Ok(hidden_states_head(hidden))
}

pub(super) struct ClassifierRoles {
    pub transform: &'static str,
    pub output: &'static str,
    pub activation: ClassifierActivation,
}

pub(super) fn token_classifier(
    roles: &mut Roles<'_>,
    hidden: usize,
    labels: usize,
    task: EncoderTask,
) -> Result<EncoderHead> {
    if task == EncoderTask::TokenClassification {
        return Ok(EncoderHead::Classification(Box::new(ClassificationHead {
            task: ClassificationTask::Token,
            transform: None,
            output: roles.linear("classifier", labels, hidden, true)?,
        })));
    }
    omit(roles, "classifier.weight", &[labels, hidden])?;
    omit(roles, "classifier.bias", &[labels])?;
    Ok(hidden_states_head(hidden))
}

impl ClassifierRoles {
    pub(super) fn bind(
        &self,
        roles: &mut Roles<'_>,
        transform: &str,
        hidden: usize,
        labels: usize,
    ) -> Result<EncoderHead> {
        self.bind_head(roles, transform, hidden, labels)
            .map(|head| EncoderHead::SequenceClassification(Box::new(head)))
    }

    pub(super) fn bind_head(
        &self,
        roles: &mut Roles<'_>,
        transform: &str,
        hidden: usize,
        labels: usize,
    ) -> Result<SequenceClassificationHead> {
        Ok(SequenceClassificationHead {
            transform: roles.linear(transform, hidden, hidden, true)?,
            activation: self.activation,
            output: roles.linear(self.output, labels, hidden, true)?,
            labels,
        })
    }

    pub(super) fn omit(
        &self,
        roles: &mut Roles<'_>,
        transform: &str,
        hidden: usize,
        labels: usize,
    ) -> Result<()> {
        omit(roles, &format!("{transform}.weight"), &[hidden, hidden])?;
        omit(roles, &format!("{transform}.bias"), &[hidden])?;
        omit(roles, &format!("{}.weight", self.output), &[labels, hidden])?;
        omit(roles, &format!("{}.bias", self.output), &[labels])
    }
}
