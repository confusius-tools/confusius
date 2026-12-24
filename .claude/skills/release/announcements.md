# Release announcements

How to write the GitHub release notes and the Discord, LinkedIn, and Bluesky posts for
a ConfUSIus release. Everything is written from the released section of
`docs/changelog.md`, never from commit messages.

Work in this order, and stop for the user's approval after step 1:

1. Release brief.
2. GitHub release notes.
3. Announcement (Discord and LinkedIn).
4. Bluesky post.

Produce text only. The user posts it.

## Writing rules

These apply to every text below.

- Address the user and say what they can now do: "Use `{chunk}` in a NIfTI filename
  to save one file per probe pose", not "Added chunked NIfTI saving".
- Only state what the changelog states. Do not add benefits, numbers, or use cases it
  does not mention.
- A highlight is a new capability or a fix most users will notice. Do not promote
  maintenance work or narrow bug fixes to fill a slot.
- A release may have no headline feature, for example one that reworks the data model
  or mostly fixes bugs. Say plainly what the release is about, use fewer highlights,
  and give the upgrade notes more room.
- Leave out Maintenance entries everywhere.

## 1. Release brief

The brief fixes what the release is about before any post is written. Show it in the
conversation and wait for the user to approve or correct it. It is not saved to a file.

```text
Headline: one sentence, what this release lets users do.

Lead highlights (2):
- Title: two or three sentences.
- Title: two or three sentences.

More highlights (4 to 6, under two themes):
Theme A
- One sentence each.
Theme B
- One sentence each.

Upgrade notes: every change that breaks existing code or files, one clause each, most
disruptive first. "None" if there are none.

Links: changelog (https://confusius.tools/latest/changelog/), plus any example, guide,
or download a highlight depends on.

Bluesky lines: the highlights to carry over, usually three to five.
```

Themes are chosen per release from what changed (for example "Multi-pose recordings",
"Napari and video"), not from the changelog section names.

## 2. GitHub release notes

A condensed changelog for people who are upgrading. Target about 450 words, however
long the changelog section is.

- Keep every breaking change. Bold the ones that affect every user.
- Merge related entries into one bullet and list all their PR links, separated by
  ` · `.
- Fold napari plugin entries into the section they belong to by type.
- Keep only the fixes a user is likely to have hit.
- Summarize documentation changes in one short paragraph with links.
- Omit a section that would be empty.
- Use inline code for API names, without cross-reference links: `[name][target]` links
  from the changelog do not render on GitHub.

```markdown
## 💥 Breaking changes

- **Change that affects everyone.** What to do instead. [#N](https://github.com/confusius-tools/confusius/pull/N)
- Change. What to do instead. [#N](...) · [#M](...)

## ✨ New features

- What you can now do. [#N](...)

## ⚡ Improvements

- What got faster or easier. [#N](...)

## 🐛 Bug fixes

- What now works. [#N](...)

## 📚 Documentation

One paragraph. [Page](link) · [Page](link)

[Full changelog for vPREV → vVERSION](https://github.com/confusius-tools/confusius/compare/vPREV...vVERSION)
```

## 3. Announcement (Discord and LinkedIn)

One text for both, written from the approved brief. Around 250 words.

```text
🚀 ConfUSIus vVERSION is out!
Two highlights in this release:

Lead highlight title! Two or three sentences, with the one call or option that
matters.

Lead highlight title! Two or three sentences.

EMOJI Theme A
One sentence per highlight, one per line.

EMOJI Theme B
One sentence per highlight, one per line.

⚠️ Upgrading? The upgrade notes as one paragraph. Check the changelog before
upgrading!

https://confusius.tools/latest/changelog/
```

- With a single lead highlight, write "The highlight of this release:". With none,
  replace the two lead paragraphs with one sentence saying what the release is about.
- Leave out the "Upgrading?" paragraph when there are no upgrade notes.
- Give two copies of the same words:
  - **Discord**: Markdown, with inline code for API names and bold theme headings.
  - **LinkedIn**: plain text. Remove backticks, bold markers, and any other Markdown,
    which LinkedIn shows as literal characters. Change nothing else.

Reference, the v0.10.0 announcement:

```text
🚀 ConfUSIus v0.10.0 is out!
Two highlights in this release:

Try beamformed IQ processing on a real recording! You can now stream a sample beamformed IQ recording and follow our new example to turn it into B-mode, power Doppler, and axial velocity. Pick your clutter filter, window width, and stride before reading a single sample.

Take your fUSI maps straight into Nilearn! Use img, metadata = data.fusi.to_nifti() to get a NiBabel image you can pass directly to Nilearn, with no temporary files. The accompanying metadata preserves timing and named dimensions for the trip back to ConfUSIus.

⚡ Multi-pose recordings and spatial transforms
Use {chunk} in a NIfTI filename to save one file per probe pose and load them back together with each pose's geometry and timing intact.
Translate, rotate, zoom, or flip a VoxelData array in world space without resampling the voxels.
Large NIfTI files now load in chunks that follow disk order, reducing fragmented reads on network drives.

🖼️ Napari and video
Open a multi-pose recording to see each probe pose as a separate layer in its acquisition position.
Scrub through your recording and watch the matching behavioral video frame in a dedicated, synchronized viewer.
Switching layers in Signals mouse mode now reads the voxel trace just once, avoiding repeated reads from disk.

⚠️ Upgrading? You'll need Python 3.12 or newer. IQ processing options are now keyword-only, custom block processors must declare their output shape and dtype, and axial velocity maps now default to spatial_kernel=1. The return values of plot_napari and the bounding-box helpers have also changed. Check the changelog before upgrading!
```

## 4. Bluesky post

The announcement distilled to the "Bluesky lines" from the brief. A single post, at
most 300 characters including the link; count them and report the count.

```text
🚀 ConfUSIus vVERSION is out!

EMOJI Highlight in a few words
EMOJI Highlight in a few words
EMOJI Highlight in a few words
EMOJI Highlight in a few words

And more! confusius.tools/latest/changelog/
```

- One emoji per line, chosen for the highlight. No hashtags, no code formatting.
- The number of lines is free: as many highlights as are worth it and fit in 300
  characters, usually three to five.
- No upgrade notes: the link covers them.

Reference, the v0.10.0 post:

```text
🚀 ConfUSIus v0.10.0 is out!

📐 Translate, rotate, zoom & flip in world space
📡 Stream IQ → B-mode, power Doppler & axial velocity
🧩 Pass maps straight to Nilearn
🎬 Videos now open in their own viewer with a separate layer list

And more! confusius.tools/latest/changelog/
```
