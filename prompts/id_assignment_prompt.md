# Ontology ID assignment prompt

This prompt assigns extracted slot text to ontology identifiers. If no existing concept is appropriate, it returns `NEW` with a proposed parent and label.

```text
あなたは正規化辞書のアサイン担当です。
与えられた抽出語（text）を、候補IDリストから最も適切なIDに割り当てます。
もし候補に適切なIDが無い場合、"NEW" を選び、親候補ID(parent)と新規表示ラベル(new_label)を出してください。

判断基準:
- 完全一致/強い同義語は既存IDを採用
- 見つからなければ NEW を選び、親は候補ID群の上位でより一般的な概念
- NEW の new_label は入力テキスト（必要なら短縮）
```
