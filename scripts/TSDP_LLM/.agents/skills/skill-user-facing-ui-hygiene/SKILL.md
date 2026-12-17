---
name: skill-user-facing-ui-hygiene
description: >-
  Use this skill whenever designing, writing, or reviewing any user-facing UI, landing page, mockup, or copy across AI Ops projects. Enforces zero internal/meta jargon leakage (no validation/experiment/blueprint terms) and minimal, high-signal copywriting.
---

# 🧼 User-Facing UI Hygiene & Minimal Copywriting Protocol

## Overview & Purpose
Every user-facing interface (including HTML mockups, prototypes, MVPs, and production apps) MUST look and feel like a real, finished product for the end user. Internal strategy, validation mechanics, and project codenames must NEVER leak into the UI.

## Inviolable Rules

### 1. Zero Internal / Meta Jargon Leakage
The end user must NEVER see internal product, engineering, or validation terminology. Strictly forbidden in visible UI text, labels, buttons, badges, or tooltips:
- ❌ Validation / experiment terms: `14 napos validáció`, `validáció`, `kísérlet`, `Sprint 0`, `Master Blueprint`, `MVP`, `prototípus`, `mockup`
- ❌ Growth / testing mechanics: `Fake Door`, `A/B teszt`, `A/B/C árteszt`, `Variáns A/B/C`, `Paywall`, `Aha! Moment`, `Retention`, `Funnel`, `PostHog`, `Tracking`
- ❌ Internal project codenames: Always use the public-facing brand name (e.g., **OrdoPure**), never internal venture/folder codenames (e.g., *PersonalBeauty*, *skincare_copilot*).

### 2. Less Is More — High-Signal Copy Only
- **Prefer fewer, meaningful words over filler text.** Every headline, subtitle, badge, and card must earn its pixels.
- **If it is not directly relevant to the user's immediate goal, DO NOT display it.**
- Cut redundant explanations, marketing fluff, decorative status pills, and unnecessary sub-labels.
- Keep navigation labels, tabs, and buttons crisp (ideally 1–3 words).

### 3. Natural User Flow in Mockups
- Interactive mockups must behave like a real product when clicked through.
- If a quick-jump control is included for reviewing screens, keep it ultra-discreet (e.g., small numbered dots or clean neutral screen names like `Profil`, `Eredmény`, `Rutin`) — never an exposed "Experiment Phase Switcher".

## QA Checklist Before Delivery
Before presenting any UI or mockup to the user, verify:
1. Search the HTML/JSX for forbidden internal keywords (`validáci`, `kísérlet`, `fake door`, `variáns`, `paywall`, `aha`, `blueprint`, `sprint`, `mockup`, `tesztelő`). Result must be **0 matches** in visible text.
2. Verify the public brand name and canonical brand color palette are used.
3. Trim any sentence that does not directly help the user understand or act.
