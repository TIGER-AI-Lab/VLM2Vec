# MMEB-V3: LoRA adapter per task

jina-embeddings-v5.1-omni-nano and jina-embeddings-v5.1-omni-small each have four task LoRA adapters (`retrieval`, `text-matching`, `clustering`, `classification`). We evaluated every MMEB-V3 task with all four adapters and reported, per task, the best of the four (selected on the test results). The table shows the adapter that gave each reported score (hit@1; ndcg_linear@5 for text and visdoc). Where adapters tie, all tied adapters are listed.

| modality | task | adapter (nano) | adapter (small) |
|---|---|---|---|
| image | A-OKVQA | retrieval | text-matching |
| image | ChartQA | retrieval | retrieval |
| image | CIRR | retrieval | classification |
| image | Country211 | retrieval | retrieval |
| image | DocVQA | retrieval | retrieval |
| image | EDIS | retrieval | retrieval |
| image | FashionIQ | retrieval | classification |
| image | GQA | retrieval | retrieval |
| image | HatefulMemes | classification | clustering |
| image | ImageNet-1K | classification | classification |
| image | ImageNet-A | classification | classification |
| image | ImageNet-R | retrieval | retrieval |
| image | InfographicsVQA | retrieval | retrieval |
| image | MCMR | retrieval | retrieval |
| image | MSCOCO | retrieval | retrieval |
| image | MSCOCO_i2t | retrieval | retrieval |
| image | MSCOCO_t2i | retrieval | retrieval |
| image | N24News | retrieval | classification |
| image | NIGHTS | retrieval | retrieval |
| image | ObjectNet | classification | classification |
| image | OK-VQA | retrieval | retrieval |
| image | OVEN | retrieval | retrieval |
| image | Place365 | retrieval | retrieval |
| image | RefCOCO | retrieval | retrieval |
| image | RefCOCO-Matching | retrieval | retrieval |
| image | ScienceQA | retrieval | retrieval |
| image | SUN397 | retrieval | retrieval |
| image | TextVQA | retrieval | text-matching |
| image | VisDial | retrieval | retrieval |
| image | Visual7W | retrieval | retrieval |
| image | Visual7W-Pointing | retrieval | retrieval |
| image | VisualNews_i2t | retrieval | retrieval |
| image | VisualNews_t2i | retrieval | retrieval |
| image | VizWiz | retrieval | retrieval |
| image | VOC2007 | retrieval | classification |
| image | WebQA | retrieval | retrieval |
| image | Wiki-SS-NQ | retrieval | retrieval |
| video | ActivityNetQA | text-matching | retrieval |
| video | Breakfast | classification | classification |
| video | Charades-STA | retrieval | retrieval |
| video | DiDeMo | retrieval | retrieval |
| video | EgoSchema | text-matching | text-matching |
| video | HMDB51 | retrieval | retrieval |
| video | K700 | retrieval | retrieval |
| video | MomentSeeker | retrieval | retrieval |
| video | MSR-VTT | retrieval | retrieval |
| video | MSVD | retrieval | retrieval |
| video | MVBench | text-matching | text-matching |
| video | NExTQA | text-matching | retrieval |
| video | QVHighlight | retrieval | retrieval |
| video | SmthSmthV2 | retrieval | retrieval |
| video | UCF101 | classification | classification |
| video | VATEX | retrieval | retrieval |
| video | Video-MME | text-matching | retrieval |
| video | YouCook2 | retrieval | retrieval |
| visdoc | MMLongBench-doc | retrieval | retrieval |
| visdoc | MMLongBench-page-fixed | retrieval | retrieval |
| visdoc | ViDoRe_arxivqa | retrieval | retrieval |
| visdoc | ViDoRe_biomedical_lectures_v2 | retrieval | retrieval |
| visdoc | ViDoRe_biomedical_lectures_v2_multilingual | retrieval | retrieval |
| visdoc | ViDoRe_docvqa | retrieval | retrieval |
| visdoc | ViDoRe_economics_reports_v2 | retrieval | retrieval |
| visdoc | ViDoRe_economics_reports_v2_multilingual | retrieval | retrieval |
| visdoc | ViDoRe_esg_reports_human_labeled_v2 | retrieval | retrieval |
| visdoc | ViDoRe_esg_reports_v2 | retrieval | text-matching |
| visdoc | ViDoRe_esg_reports_v2_multilingual | retrieval | text-matching |
| visdoc | ViDoRe_infovqa | retrieval | retrieval |
| visdoc | ViDoRe_shiftproject | retrieval | retrieval |
| visdoc | ViDoRe_syntheticDocQA_artificial_intelligence | retrieval | retrieval |
| visdoc | ViDoRe_syntheticDocQA_energy | retrieval | retrieval |
| visdoc | ViDoRe_syntheticDocQA_government_reports | retrieval | retrieval |
| visdoc | ViDoRe_syntheticDocQA_healthcare_industry | retrieval | retrieval |
| visdoc | ViDoRe_tabfquad | retrieval | retrieval |
| visdoc | ViDoRe_tatdqa | retrieval | retrieval |
| visdoc | ViDoSeek-doc | retrieval | retrieval |
| visdoc | ViDoSeek-page-fixed | retrieval | text-matching |
| visdoc | VisRAG_ArxivQA | retrieval | retrieval |
| visdoc | VisRAG_ChartQA | retrieval | retrieval |
| visdoc | VisRAG_InfoVQA | retrieval | retrieval |
| visdoc | VisRAG_MP-DocVQA | retrieval | retrieval |
| visdoc | VisRAG_PlotQA | retrieval | retrieval |
| visdoc | VisRAG_SlideVQA | retrieval | retrieval |
| audio | AVE | retrieval | retrieval |
| audio | Clotho | retrieval | retrieval |
| audio | CREMA-D | classification | text-matching |
| audio | ESC-50 | retrieval | retrieval |
| audio | NSynth | retrieval | retrieval |
| audio | SoundDescs | retrieval | retrieval |
| audio | SpeechCOCO | retrieval | text-matching |
| audio | SpeechCommands | text-matching | retrieval |
| audio | TUTSound | clustering | text-matching |
| audio | TUTSound(hard) | classification / clustering / retrieval / text-matching | text-matching |
| audio | UrbanSound8K | retrieval | retrieval |
| text | 2wikimqa | retrieval | retrieval |
| text | aops | clustering | clustering |
| text | Audience-v1 | retrieval | retrieval |
| text | Bioinformatics | retrieval | retrieval |
| text | Biology | clustering | retrieval |
| text | biology | clustering | retrieval |
| text | Books | retrieval | retrieval |
| text | Clarity-v1 | retrieval | retrieval |
| text | core17-instructions | retrieval | text-matching |
| text | earth_science | retrieval | retrieval |
| text | economics | text-matching | retrieval |
| text | Format-v1 | clustering | retrieval |
| text | IIYi-Clinical | retrieval | retrieval |
| text | Language-v1 | retrieval | retrieval |
| text | leetcode | retrieval | retrieval |
| text | Legal Document | retrieval | retrieval |
| text | Length-v1 | retrieval | retrieval |
| text | Medical Case | retrieval | retrieval |
| text | Medical-Sciences | retrieval | retrieval |
| text | MedQA-Diag | retrieval | retrieval |
| text | MedXpertQA-Exam | retrieval | retrieval |
| text | Movies | retrieval | retrieval |
| text | NanoArguAna | retrieval | retrieval |
| text | NanoClimateFEVER | retrieval | retrieval |
| text | NanoDBPedia | retrieval | retrieval |
| text | NanoFEVER | retrieval | retrieval |
| text | NanoFiQA2018 | retrieval | retrieval |
| text | NanoHotpotQA | retrieval | retrieval |
| text | NanoMSMARCO | retrieval | retrieval |
| text | NanoNFCorpus | retrieval | retrieval |
| text | NanoNQ | retrieval | retrieval |
| text | NanoQuoraRetrieval | text-matching | retrieval |
| text | NanoSCIDOCS | retrieval | retrieval |
| text | NanoSciFact | retrieval | retrieval |
| text | NanoTouche2020 | retrieval | retrieval |
| text | narrativeqa | text-matching | retrieval |
| text | needle | retrieval | retrieval |
| text | news21-instructions | retrieval | retrieval |
| text | passkey | text-matching | retrieval |
| text | People | retrieval | retrieval |
| text | PMC-Clinical | retrieval | retrieval |
| text | PMC-Treatment | retrieval | retrieval |
| text | pony | clustering | clustering |
| text | psychology | retrieval | text-matching |
| text | qmsum | retrieval | retrieval |
| text | robotics | retrieval | retrieval |
| text | robust04-instructions | retrieval | retrieval |
| text | Source-v1 | retrieval | retrieval |
| text | stackoverflow | retrieval | text-matching |
| text | summ_screen_fd | retrieval | retrieval |
| text | sustainable_living | retrieval | text-matching |
| text | theoremqa_questions | clustering | retrieval |
| text | theoremqa_theorems | retrieval | retrieval |
| tool | apibank | text-matching | retrieval |
| tool | apigen | retrieval | retrieval |
| tool | appbench | retrieval | retrieval |
| tool | autotools-food | clustering | clustering |
| tool | autotools-music | clustering | retrieval |
| tool | autotools-weather | classification | retrieval |
| tool | craft-math-algebra | retrieval | retrieval / text-matching |
| tool | craft-tabmwp | retrieval | retrieval |
| tool | craft-vqa | retrieval | retrieval |
| tool | gorilla-huggingface | retrieval | retrieval |
| tool | gorilla-pytorch | retrieval | retrieval / text-matching |
| tool | gorilla-tensor | clustering / retrieval / text-matching | clustering / retrieval / text-matching |
| tool | gpt4tools | retrieval | retrieval |
| tool | gta | retrieval | retrieval |
| tool | metatool | retrieval | text-matching |
| tool | mnms | retrieval | retrieval |
| tool | restgpt-spotify | retrieval | retrieval |
| tool | restgpt-tmdb | retrieval | retrieval |
| tool | reversechain | retrieval | retrieval |
| tool | rotbench | retrieval | clustering |
| tool | t-eval-dialog | retrieval | clustering / retrieval |
| tool | t-eval-step | text-matching | retrieval |
| tool | taskbench-daily | retrieval | retrieval |
| tool | taskbench-huggingface | clustering | clustering |
| tool | taskbench-multimedia | retrieval | retrieval |
| tool | tool-be-honest | retrieval | retrieval |
| tool | toolace | retrieval | retrieval |
| tool | toolalpaca | retrieval | retrieval |
| tool | toolbench | retrieval | retrieval |
| tool | toolbench-sam | text-matching | retrieval |
| tool | toolemu | clustering / text-matching | retrieval / text-matching |
| tool | tooleyes | retrieval | clustering |
| tool | toolink | retrieval | text-matching |
| tool | toollens | text-matching | text-matching |
| tool | ultratool | retrieval | retrieval |
| gui | GAE-GUIAct_q2s | retrieval | retrieval |
| gui | GAE-GUIAct_q2t | retrieval | retrieval |
| gui | GAE-GUIAct_s2s | clustering | retrieval |
| gui | GAE-GUIAct_t2s | retrieval | classification |
| gui | GAE-Mind2Web_q2s | retrieval | text-matching |
| gui | GAE-Mind2Web_q2t | retrieval | retrieval |
| gui | GAE-Mind2Web_s2s | retrieval | clustering |
| gui | GAE-Mind2Web_t2s | retrieval | text-matching |
| memory | DeepPlanning | retrieval | retrieval |
| memory | KnowMeBench | retrieval | retrieval |
| memory | PeerQA | retrieval | retrieval / text-matching |
| memory | REALTALK | retrieval | retrieval |

## Count of tasks per adapter

| adapter | nano | small |
|---|---|---|
| retrieval | 157 | 149 |
| text-matching | 14 | 20 |
| clustering | 11 | 8 |
| classification | 8 | 10 |
| tie: classification / clustering / retrieval / text-matching | 1 | 0 |
| tie: clustering / retrieval | 0 | 1 |
| tie: clustering / retrieval / text-matching | 1 | 1 |
| tie: clustering / text-matching | 1 | 0 |
| tie: retrieval / text-matching | 0 | 4 |
| total | 193 | 193 |
