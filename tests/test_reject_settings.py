from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from app.analysis.quality import reject_face_measurements
from app.analysis.rejects import (
    assess_block, reject_settings, REJECT_OPTIONS_DEFAULTS, SHARPNESS_DEFAULTS,
)
from app.core.assessment_cache import AssessmentCache, signature
from app.core.config import load_config
from app.analysis.grouping import select_group_series
from app.analysis.scoring import select_portrait
from app.analysis.face_insightface import InsightFaceAnalyzer
from app.core.models import FaceAssessment, FrameAssessment, PhotoFile


def face(identity=0, **changes):
    descriptor = [0.] * 8
    descriptor[identity] = 1.
    fields = dict(bbox=(100*identity, 0, 100*identity+96, 100),
                  center=(.5, .5), size_fraction=.05, eye_open_left=.8, eye_open_right=.8,
                  smile=.5, expression=.8, face_sharpness=.8, eye_sharpness=.8,
                  technical=.8, quality=.8, descriptor=descriptor,
                  head_pose_confidence=.9, portrait_preference_score=.8,
                  portrait_preference_reliable=True)
    fields.update(changes)
    return FaceAssessment(**fields)


def frame(index, *faces, **changes):
    return FrameAssessment(PhotoFile(Path(f'IMG_{index:04d}.jpg'), datetime(2026,1,1), index, '.jpg'),
                           list(faces), changes.pop('technical', .8), **changes)


def run(frames, mode='portrait', **settings):
    assess_block(frames, mode, lambda: None, settings)
    return [f.reject_reason for f in frames]


class RejectCriteriaTests(unittest.TestCase):
    def test_default_preserves_original_absolute_checks(self):
        frames = [frame(1, face(face_sharpness=.1, eye_sharpness=.1)),
                  frame(2, face(eye_open_left=.1, eye_open_right=.1)),
                  frame(3, face(head_yaw_deg=72)), frame(4, face(head_pitch_deg=-48)),
                  frame(5, preview_sharpness=.01), frame(6, face()),
                  frame(7, face(face_sharpness=.1, eye_sharpness=.8)),
                  frame(8, face(eye_open_left=.1)), frame(9, face(detection_confidence=.54, face_sharpness=0, eye_sharpness=0)),
                  frame(10, face(head_yaw_deg=71.99))]
        expected = ['Нерезкое лицо (1 из 1)', 'Закрыты глаза (1 из 1)',
                    'Сильный поворот головы (1 из 1)', 'Сильный поворот головы (1 из 1)',
                    'Очень низкая резкость всего кадра, лица не обнаружены', '', '', '', '', '']
        self.assertEqual(run(frames), expected)
        self.assertEqual(run(frames, **load_config()['rejects']), expected)

    def test_each_switch_independent_and_reassessment_clears_old_reason(self):
        f = frame(1, face(face_sharpness=.02, eye_sharpness=.02, eye_open_left=.05,
                          eye_open_right=.05, head_yaw_deg=80))
        baseline = run([f])[0]
        for key, reason in [('sharpness_enabled','Нерезкое лицо'),('closed_eyes_enabled','Закрыты глаза'),('head_turn_enabled','Сильный поворот головы')]:
            with self.subTest(key=key):
                self.assertIn(reason, baseline)
                self.assertNotIn(reason, run([f], **{key:False})[0])
        self.assertEqual(run([f], sharpness_enabled=False, closed_eyes_enabled=False, head_turn_enabled=False), [''])
        self.assertEqual(run([frame(2, preview_sharpness=.01)], sharpness_enabled=False), [''])

    def test_eye_and_head_thresholds(self):
        f = frame(1, face(eye_open_left=.30, eye_open_right=.30, head_yaw_deg=60, head_pitch_deg=40))
        self.assertEqual(run([f]), [''])
        self.assertIn('Закрыты глаза', run([f], closed_eyes_threshold=.31)[0])
        self.assertIn('Сильный поворот', run([f], portrait_yaw_deg=59)[0])
        self.assertIn('Сильный поворот', run([f], pitch_deg=40)[0])
        self.assertIn('Сильный поворот', run([f], 'group')[0])
        self.assertEqual(run([f], 'group', group_yaw_deg=61), [''])
        f.faces[0].head_pose_confidence=.3
        self.assertEqual(run([f], 'group'), [''])

    def test_normalization_is_optional_secondary_evidence(self):
        f = frame(1, face(face_sharpness=.12, eye_sharpness=.12, normalized_face_sharpness=.35))
        self.assertIn('Нерезкое лицо', run([f])[0])
        self.assertEqual(run([f], size_normalization_enabled=True), [''])
        f.faces[0].normalized_face_sharpness=None
        self.assertIn('Нерезкое лицо', run([f], size_normalization_enabled=True)[0])
        f.faces[0].face_sharpness=.5; f.faces[0].normalized_face_sharpness=.01
        self.assertEqual(run([f], size_normalization_enabled=True), [''])

    def test_relative_sharpness_and_drop_threshold(self):
        frames=[frame(1,face()),frame(2,face(face_sharpness=.4,eye_sharpness=.4)),frame(3,face())]
        self.assertEqual(run(frames), ['', '', ''])
        self.assertIn('относительно дублей', run(frames, relative_sharpness_enabled=True)[1])
        self.assertEqual(run(frames, relative_sharpness_enabled=True, relative_sharpness_drop=.60), ['', '', ''])
        self.assertEqual(run(frames, relative_sharpness_enabled=True, sharpness_enabled=False), ['', '', ''])
        self.assertEqual(run(frames[:2], relative_sharpness_enabled=True), ['', ''])

    def test_relative_comparison_excludes_wrong_identity_scale_pose_eyes_and_uncertain(self):
        for change in (dict(descriptor=[0.,1.]+[0.]*6),dict(bbox=(0,0,180,180)),
                       dict(head_yaw_deg=25),dict(head_pose_confidence=.2),
                       dict(eye_open_left=.3),dict(landmarks_reliable=False),dict(detection_confidence=.58)):
            with self.subTest(change=change):
                frames=[frame(1,face()),frame(2,face(face_sharpness=.4,eye_sharpness=.4,**change)),frame(3,face())]
                self.assertNotIn('относительно дублей', run(frames,relative_sharpness_enabled=True)[1])

    def test_relative_ambiguous_group_match_and_blurry_references(self):
        frames=[frame(1,face(),face()),frame(2,face(face_sharpness=.4,eye_sharpness=.4)),frame(3,face(),face())]
        self.assertEqual(run(frames,'group',relative_sharpness_enabled=True)[1], '')
        frames=[frame(1,face(face_sharpness=.15,eye_sharpness=.2)),frame(2,face(face_sharpness=.11,eye_sharpness=.4)),frame(3,face(face_sharpness=.15,eye_sharpness=.2))]
        self.assertEqual(run(frames,relative_sharpness_enabled=True)[1], '')

    def test_expression_presets_and_switch(self):
        f=[frame(1,face()),frame(2,face(expression=.60,portrait_preference_score=.40)),frame(3,face())]
        self.assertIn('Неудачное выражение',run(f)[1]);self.assertEqual(run(f,expression_enabled=False)[1],'')
        self.assertEqual(run(f,expression_preset='obvious')[1],'')
        f[1].faces[0].expression=.65; f[1].faces[0].portrait_preference_score=.46
        self.assertEqual(run(f)[1],'');self.assertIn('Неудачное выражение',run(f,expression_preset='strict')[1])
        self.assertEqual(run(f[:2],expression_preset='strict')[1],'')

    def test_exposure_switches_and_presets(self):
        f=[frame(1,face(exposure_mean=.91,exposure_white_fraction=.55,exposure_black_fraction=0)),
           frame(2,face(exposure_mean=.10,exposure_white_fraction=0,exposure_black_fraction=.8)),
           frame(3,face(exposure_mean=.77,exposure_white_fraction=.29,exposure_black_fraction=0)),
           frame(4,face(exposure_mean=.19,exposure_white_fraction=0,exposure_black_fraction=.44)),frame(5,face())]
        self.assertEqual(run(f),['']*5)
        self.assertEqual(run(f,overexposure_enabled=True),['Пересвет лица (1 из 1)','','','',''])
        self.assertEqual(run(f,underexposure_enabled=True),['','Недодержка лица (1 из 1)','','',''])
        self.assertEqual(run(f,overexposure_enabled=True,underexposure_enabled=True,exposure_preset='standard'),
                         ['Пересвет лица (1 из 1)','Недодержка лица (1 из 1)','Пересвет лица (1 из 1)','Недодержка лица (1 из 1)',''])

    def test_group_fraction_counts_faces_not_defects_and_preserves_denominator(self):
        f=frame(1,face(eye_open_left=.1,eye_open_right=.1,head_yaw_deg=85),face(1),face(2),face(3),face(4,detection_confidence=.4))
        self.assertEqual(run([f],'group'),[''])
        self.assertIn('Закрыты глаза (1 из 5)',run([f],'group',group_defective_fraction=.20)[0])
        self.assertEqual(run([f],'group',group_defective_fraction=.21),[''])
        f.faces[1].eye_open_left=f.faces[1].eye_open_right=.1
        self.assertIn('Закрыты глаза (2 из 5)',run([f],'group')[0])
        self.assertEqual(run([f],'group',group_defective_fraction=.41),[''])

    def test_no_mutation_of_measurements_or_scores(self):
        f=frame(1,face(exposure_mean=.9,exposure_white_fraction=.9));old=deepcopy(f.faces)
        run([f],overexposure_enabled=True,size_normalization_enabled=True)
        self.assertEqual(f.faces,old)

    def test_group_reject_changes_red_eligibility_without_changing_ranking(self):
        cfg=load_config();cfg['group'].update(min_people=4,find_headswap_candidates=False,camera_attention_enabled=False)
        frames=[]
        for i, pref in enumerate((.95,.7,.6)):
            fs=[face(j,center=((j+.5)/4,.5),portrait_preference_score=pref) for j in range(4)]
            if i==0: fs[0].exposure_mean=.95;fs[0].exposure_white_fraction=.9
            frames.append(frame(i,*fs))
        run(frames,'group',overexposure_enabled=False,group_defective_fraction=.25)
        result,_=select_group_series(frames,cfg,diagnostic_log=False)
        self.assertEqual(result.main.photo,frames[0].photo)
        run(frames,'group',overexposure_enabled=True,group_defective_fraction=.25)
        result,_=select_group_series(frames,cfg,diagnostic_log=False)
        self.assertEqual(result.main.photo,frames[1].photo)
        run(frames,'group',overexposure_enabled=True,group_defective_fraction=.40)
        result,_=select_group_series(frames,cfg,diagnostic_log=False)
        self.assertEqual(result.main.photo,frames[0].photo)

    def test_portrait_reject_exclusion_keeps_existing_selection(self):
        cfg=load_config()
        frames=[frame(1,face(portrait_preference_score=.95,exposure_mean=.9,exposure_white_fraction=.9)),
                frame(2,face(portrait_preference_score=.8)),frame(3,face(portrait_preference_score=.7))]
        run(frames);self.assertEqual(select_portrait([f for f in frames if not f.reject_reason],cfg).photo,frames[0].photo)
        run(frames,overexposure_enabled=True)
        self.assertEqual(select_portrait([f for f in frames if not f.reject_reason],cfg).photo,frames[1].photo)

    def test_validation(self):
        for settings in ({'group_defective_fraction':0},{'pitch_deg':float('nan')},
                         {'expression_preset':'invalid'},{'overexposure_enabled':'false'}, {'relative_sharpness_drop':True}):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError): reject_settings(settings)
                self.assertEqual(reject_settings(settings,tolerant=True),SHARPNESS_DEFAULTS|REJECT_OPTIONS_DEFAULTS)


class RejectMeasurementsTests(unittest.TestCase):
    def test_synthetic_exposure_and_small_faces(self):
        for value in (0,128,255):
            normalized,mean,white,black=reject_face_measurements(np.full((200,160,3),value,dtype=np.uint8))
            self.assertEqual(normalized,0.)
            self.assertAlmostEqual(mean,value/255)
            self.assertEqual(white,float(value==255));self.assertEqual(black,float(value==0))
        self.assertEqual(reject_face_measurements(np.zeros((40,60,3),np.uint8)),(None,)*4)
        self.assertIsNone(reject_face_measurements(np.zeros((60,60,3),np.uint8))[0])

    def test_exposure_ignores_white_background_at_crop_edges(self):
        rgb=np.full((160,160,3),255,np.uint8);rgb[20:145,20:140]=120
        _,mean,white,_=reject_face_measurements(rgb)
        self.assertAlmostEqual(mean,120/255); self.assertEqual(white,0)

    def test_measurements_populated_by_actual_analyzer_path_with_mock_detector(self):
        cfg=load_config()
        detector=SimpleNamespace(bbox=[10,10,110,110],det_score=.95,embedding=np.ones(8),landmark_2d_106=None)
        analyzer=InsightFaceAnalyzer.__new__(InsightFaceAnalyzer)
        analyzer.config=cfg;analyzer.mode='portrait';analyzer.max_faces=0;analyzer.portrait_preference=None
        analyzer.app=SimpleNamespace(get=lambda *args,**kw:[detector])
        result=analyzer._analyze_once(frame(1).photo,np.full((160,160,3),255,np.uint8))
        self.assertEqual(len(result.faces),1)
        f=result.faces[0]
        self.assertEqual((f.normalized_face_sharpness,f.exposure_mean,f.exposure_white_fraction,f.exposure_black_fraction),(0.,1.,1.,0.))
        self.assertIn('Пересвет',run([result],overexposure_enabled=True,sharpness_enabled=False)[0])

    def test_cache_round_trip_and_thresholds_do_not_invalidate(self):
        with TemporaryDirectory() as d:
            path=Path(d);model_root=path/'models'/'insightface';model_root.mkdir(parents=True)
            cfg=load_config();analyzer=SimpleNamespace(config=cfg,model_root=model_root,mode='portrait',backend_name='cpu')
            profile=signature(analyzer,1600,True)
            cfg['rejects']['overexposure_enabled']=True;cfg['rejects']['closed_eyes_threshold']=.4
            self.assertEqual(profile,signature(analyzer,1600,True))
            f=frame(1,face(normalized_face_sharpness=.7,exposure_mean=.93,exposure_white_fraction=.85,exposure_black_fraction=0))
            cache=AssessmentCache(path/'cache.db')
            try:
                cache.write(profile,f,'stamp');loaded=cache.read(profile,f.photo,'stamp')
                self.assertEqual(loaded.faces,f.faces)
                self.assertEqual(run([loaded]),['']);self.assertIn('Пересвет',run([loaded],overexposure_enabled=True)[0])
                self.assertEqual(cache.read(profile,f.photo,'stamp').reject_reason,'')
            finally: cache.close()


if __name__ == '__main__':
    unittest.main()
