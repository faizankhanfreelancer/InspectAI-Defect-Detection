"""Create results charts from measured exports and the historical assignment."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .core import atomic, read


def summarize(phase):
    paths=sorted(phase.glob("*/evaluation/summary.csv"))
    if not paths:
        raise FileNotFoundError(f"No measured results in {phase}")
    rows=pd.concat([pd.read_csv(path).assign(arm=path.parent.parent.name) for path in paths],ignore_index=True)
    atomic(phase/"comparison.csv",lambda temp: rows.to_csv(temp,index=False))
    for mode in ("fixed","calibrated"):
        selected=rows[rows.threshold_mode==mode]
        for metric,label in (("dice","Macro Dice"),("small_recall","Small-component recall"),("iou","Macro IoU")):
            fig,ax=plt.subplots(figsize=(9,4))
            selected.pivot(index="condition",columns="arm",values=metric).plot(ax=ax,marker="o")
            ax.set(ylabel=label,ylim=(0,1))
            fig.tight_layout()
            fig.savefig(phase/f"{mode}_{metric}.png",dpi=160)
            plt.close(fig)
    for path in phase.glob("*/evaluation/per_class.csv"):
        table=pd.read_csv(path)
        condition=table[(table.condition=="clean")&(table.threshold_mode=="fixed")]
        fig,axes=plt.subplots(1,4,figsize=(10,3))
        for ax,(_,row) in zip(axes,condition.iterrows()):
            mat=np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=np.int64)
            ax.imshow(np.log1p(mat),cmap="Blues")
            ax.set(title=f"Class {int(row.label)}",xticks=[0,1],yticks=[0,1],xticklabels=["Neg","Pos"],yticklabels=["Neg","Pos"])
            for (y,x),v in np.ndenumerate(mat):
                ax.text(x,y,f"{v:,}",ha="center",va="center",fontsize=8,
                        color="white" if np.log1p(v)>.55*np.log1p(mat.max()) else "black")
        fig.supxlabel("Predicted")
        fig.supylabel("Actual")
        fig.tight_layout()
        fig.savefig(path.parent/"confusions_clean_fixed.png",dpi=165)
        plt.close(fig)
    histories=list(phase.glob("*/history.json"))
    if histories:
        fig, axes=plt.subplots(1,2,figsize=(11,4))
        for path in histories:
            data=pd.DataFrame(read(path))
            for ax,column in zip(axes,("objective","val_macro_dice")):
                ax.plot(data.epoch,data[column],marker="o",label=path.parent.name)
                ax.set(xlabel="Epoch",ylabel=column.replace("_"," "))
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(phase/"learning_curves.png",dpi=165)
        plt.close(fig)
    return phase/"comparison.csv"


def assignment(output,figure):
    styles=getSampleStyleSheet()
    regular,bold="Helvetica","Helvetica-Bold"
    fonts=Path("/usr/share/fonts/truetype/dejavu")
    if (fonts/"DejaVuSans.ttf").is_file():
        regular,bold="ReportRegular","ReportBold"
        pdfmetrics.registerFont(TTFont(regular,str(fonts/"DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont(bold,str(fonts/"DejaVuSans-Bold.ttf")))
    styles["Heading1"].fontName=bold
    styles["BodyText"].fontName=regular
    styles["BodyText"].fontSize=10.5
    styles["BodyText"].leading=15
    story=[]
    def h(text):
        story.append(Paragraph(text,styles["Heading1"]))
    def p(text):
        story.extend([Paragraph(text,styles["BodyText"]),Spacer(1,9)])
    def table(rows,widths):
        block=Table(rows,colWidths=widths)
        block.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#233f55")),
                                    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#eaf0f5"),colors.white]),
                                    ("FONTNAME",(0,0),(-1,0),bold),("FONTNAME",(0,1),(-1,-1),regular),
                                    ("FONTSIZE",(0,0),(-1,-1),8.5),("BOTTOMPADDING",(0,0),(-1,-1),7)]))
        story.extend([block,Spacer(1,12)])
    h("Illumination invariant micro defect detection")
    p("Preliminary university assignment | Four-class Severstal steel segmentation")
    h("Motivation and research gap")
    p("A reflection can trigger a defect prediction, while glare suppression can remove evidence of a genuine small or thin defect. "
      "The project tests the joint false-alarm and defect-recall trade-off on paired images with reproducible illumination changes.")
    h("Literature and scope")
    p("TLU-Net evaluates transfer learning on Severstal [1]. ID-MSNet uses multi-scale segmentation on SD-saliency-900 [2]. "
      "SpecSeg predicts highlight masks [3]. Photometric stereo uses multiple controlled lighting directions [4]. "
      "The candidate contribution is a bounded correction to steel defect logits coupled with a background-only paired loss and class-wise preservation tests.")
    h("Architecture")
    story.extend([Image(str(figure),width=444,height=71),Spacer(1,10)])
    p("DPGS-C preserves the four-channel EfficientNet-B3 U-Net initialized with C.pt. The 32-parameter gate starts at exact identity. "
      "A smooth brightness cue controls suppression, while a fine-detail veto protects high-frequency structure. The paired loss excludes all annotated defects.")
    story.append(PageBreak())
    h("Data and controlled experiments")
    p("Use native-height 256 by 512 tiles with 64-pixel overlap and whole-image stitching. Decode one-based column-major RLE. "
      "Keep groups intact across train, validation and held-out test. Balance training crops and check actual post-augmentation class support.")
    table([["Arms","Control"],["E1 / E2","Frozen A.pt and C.pt"],["E3 / E4","Standard C and class/micro-aware C"],
           ["E5 / E6","Gate and paired loss separately"],["E7","Complete DPGS-C"]],[88,339])
    h("Historical exploratory results")
    table([["Model","Accuracy","Bal. acc.","Precision","Recall","F1/Dice","IoU"],
           ["A.pt","99.38%","84.13%","30.80%","68.72%","38.76%","26.55%"],
           ["C.pt","99.57%","83.57%","43.59%","67.40%","48.82%","35.95%"]],[55,62,61,65,52,67,55])
    p("The 300-image historical run assumed ImageNet normalization and threshold 0.5. Precision, recall, F1/Dice and IoU are macro metrics. "
      "Background dominates pixel accuracy. The exact pretrained training split is unavailable, so overlap cannot be ruled out.")
    h("Evaluation and acceptance")
    p("The preregistered pilot uses paired groups, clean Dice and micro-defect noninferiority, an effect-size and confidence-interval gate for new Class 1/2 false positives, and latency checks.")
    story.append(PageBreak())
    h("Historical confusion counts and pilot limitations")
    table([["A.pt class","TP","TN","FP","FN"],["1","33,726","122,613,103","204,771","28,400"],
           ["2","9,050","122,790,981","76,460","3,509"],["3","2,134,097","119,168,967","929,064","647,872"],
           ["4","409,003","121,300,243","1,010,370","160,384"]],[86,84,87,86,84])
    p("Counts are one-vs-rest pixels from the supplied exploratory A.pt run. Equivalent C.pt counts were unavailable.")
    table([["Earlier pilot","Clean Dice","Synthetic-glare Dice"],["A original","39.05%","36.07%"],
           ["C original","46.15%","40.56%"],["RAMFF base","35.53%","30.07%"],["RAMFF gate + loss","35.52%","30.11%"]],
          [152,117,158])
    h("Conclusion")
    p("The earlier glare pilot did not pass. Under limited training coverage its joint arm reduced newly triggered Class 1/2 false positives by two pixels. "
      "Small-defect preservation was inconclusive. The reconstruction has local software verification. Real T4 training and held-out results are pending.")
    h("References")
    for ref in ("[1] Damacharla et al. TLU-Net (2021). arXiv:2101.06915.",
                "[2] Saberironaghi et al. ID-MSNet (2026). doi:10.3390/a19040294.",
                "[3] Anwer et al. SpecSeg (2022). doi:10.3390/s22176552.",
                "[4] Saiz et al. Steel photometric stereo (2022). doi:10.3390/s22030882."):
        p(ref)
    doc=SimpleDocTemplate(str(output), pagesize=A4, leftMargin=70,rightMargin=70,topMargin=46,bottomMargin=44)
    def footer(canvas,document):
        canvas.setFont(regular,8)
        canvas.drawString(70,28,"DPGS-C | Historical evidence and reconstructed protocol")
        canvas.drawRightString(A4[0]-70,28,str(document.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    if doc.page>5:
        raise ValueError("Assignment exceeded five pages")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--assignment",type=Path)
    parser.add_argument("--figure",type=Path)
    parser.add_argument("--results",type=Path)
    args=parser.parse_args()
    if args.assignment:
        assignment(args.assignment,args.figure)
    if args.results:
        summarize(args.results)
