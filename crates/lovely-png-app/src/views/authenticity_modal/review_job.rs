use super::*;
use gpui::Task;

// Each scan owns its receiving task. Leaving the tool or stopping a scan drops
// that task, disconnecting the sender before the next model invocation.
pub(super) struct ReviewJob<T> {
    task: Option<Task<()>>,
    pub progress: Option<(usize, usize, String)>,
    pub result: Option<T>,
    pub error: Option<String>,
}
impl<T> Default for ReviewJob<T> {
    fn default() -> Self {
        Self {
            task: None,
            progress: None,
            result: None,
            error: None,
        }
    }
}

enum Update<T> {
    Step(usize, usize, String),
    Complete(Result<T, String>),
}

impl<T: Send + 'static> ReviewJob<T> {
    pub fn running(&self) -> bool {
        self.progress.is_some()
    }

    pub fn start(
        cx: &mut Context<AuthenticityModalView>,
        access: fn(&mut AuthenticityModalView) -> &mut Self,
        scan: impl FnOnce(&mut dyn FnMut(usize, usize, String) -> bool) -> Result<T, String>
            + Send
            + 'static,
    ) -> Self {
        let (tx, rx) = async_channel::unbounded();
        cx.background_executor()
            .spawn(async move {
                let result =
                    scan(&mut |n, total, label| tx.try_send(Update::Step(n, total, label)).is_ok());
                let _ = tx.try_send(Update::Complete(result));
            })
            .detach();
        let task = cx.spawn(async move |this, cx| {
            while let Ok(message) = rx.recv().await {
                if this
                    .update(cx, |view, cx| {
                        let job = access(view);
                        match message {
                            Update::Step(n, total, label) => job.progress = Some((n, total, label)),
                            Update::Complete(result) => {
                                job.progress = None;
                                match result {
                                    Ok(out) => job.result = Some(out),
                                    Err(error) => job.error = Some(error),
                                }
                            }
                        }
                        cx.notify();
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            task: Some(task),
            progress: Some((0, 1, String::new())),
            ..Default::default()
        }
    }

    pub fn status(
        &self,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<AuthenticityModalView>,
        access: fn(&mut AuthenticityModalView) -> &mut Self,
    ) -> Div {
        let mut row = div()
            .flex()
            .items_center()
            .gap(px(10.))
            .w_full()
            .text_xs()
            .text_color(theme.text_secondary);
        if let Some((n, total, label)) = &self.progress {
            row = row
                .child(
                    div()
                        .min_w_0()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .gap(px(5.))
                        .child(div().truncate().child(format!("{label}   {n} / {total}")))
                        .child(
                            div()
                                .w_full()
                                .rounded(px(3.))
                                .h(px(5.))
                                .bg(theme.track_bg)
                                .child(
                                    div()
                                        .h_full()
                                        .rounded(px(3.))
                                        .bg(theme.accent)
                                        .w(relative(*n as f32 / (*total).max(1) as f32)),
                                ),
                        ),
                )
                .child(
                    compact_button_with_icon(
                        "stop-review",
                        IconName::X,
                        tr(lang, "停止", "Stop"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let job = access(this);
                        job.task = None;
                        job.progress = None;
                        cx.notify();
                    })),
                );
        } else if let Some(e) = &self.error {
            row = row
                .text_color(theme.danger)
                .child(truncate_display_label(e, 200));
        }
        row
    }
}

pub(super) fn metric_row(
    label: impl Into<SharedString>,
    score: f32,
    suffix: String,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(12.))
        .w_full()
        .text_xs()
        .child(
            div()
                .w(relative(0.43))
                .truncate()
                .text_color(theme.text_primary)
                .child(label.into()),
        )
        .child(
            div()
                .flex_1()
                .h(px(7.))
                .rounded(px(4.))
                .bg(theme.track_bg)
                .child(
                    div()
                        .h_full()
                        .rounded(px(4.))
                        .bg(theme.info)
                        .w(relative(score.clamp(0., 1.))),
                ),
        )
        .child(
            div()
                .w(px(48.))
                .text_right()
                .font(mono_font())
                .text_color(theme.text_primary)
                .child(format!("{:.1}", 100. * score)),
        )
        .child(
            div()
                .w(px(144.))
                .text_right()
                .text_color(theme.text_secondary)
                .child(suffix),
        )
}
