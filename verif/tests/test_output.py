from types import SimpleNamespace
from io import StringIO
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
import verif.axis
import verif.data
import verif.metric
import verif.output
import numpy as np


class TestOutput(unittest.TestCase):
    def test_text(self):
        inputs = [verif.input.get_input("verif/tests/files/file_sigdig.txt")]
        data = verif.data.Data(inputs=inputs)
        metric = verif.metric.Obs()

        output = verif.output.Standard(metric)
        output.text(data)

        output.axis = verif.axis.Time()
        output.text(data)

    def test_location_info_on_pick(self):
        fig, axes = plt.subplots()
        points = axes.scatter([1, 2], [3, 4])
        output = verif.output.Standard(verif.metric.Mae())
        output.locinfo = True
        output._add_location_info(axes, points, np.array([42, 43]))

        event = SimpleNamespace(
            artist=points,
            mouseevent=SimpleNamespace(inaxes=axes, xdata=1, ydata=3),
            ind=np.array([1]),
        )
        fig.canvas.callbacks.process("pick_event", event)

        self.assertEqual(points.get_picker(), 5)
        self.assertEqual(len(axes.texts), 1)
        self.assertEqual(axes.texts[0].get_text(), "ID: 43")
        self.assertTrue(axes.texts[0].get_visible())
        output._clear_location_info()
        plt.close(fig)

    def test_location_info_dismissed_by_empty_click(self):
        fig, axes = plt.subplots()
        points = axes.scatter([1, 2], [3, 4])
        axes.set_xlim(0, 3)
        axes.set_ylim(0, 5)
        output = verif.output.Standard(verif.metric.Mae())
        output.locinfo = True
        output._add_location_info(axes, points, [42, 43])
        fig.canvas.draw()

        def click(x, y, button=1):
            px, py = axes.transData.transform((x, y))
            event = MouseEvent("button_press_event", fig.canvas, px, py, button=button)
            fig.canvas.callbacks.process("button_press_event", event)

        click(1, 3)
        annotation = axes.texts[0]
        self.assertTrue(annotation.get_visible())
        self.assertEqual(annotation.get_text(), "ID: 42")

        click(2, 4)
        self.assertTrue(annotation.get_visible())
        self.assertEqual(annotation.get_text(), "ID: 43")

        click(0.5, 0.5, button=3)
        self.assertTrue(annotation.get_visible())
        owner = object()
        fig.canvas.widgetlock(owner)
        click(0.5, 0.5)
        self.assertTrue(annotation.get_visible())
        fig.canvas.widgetlock.release(owner)

        click(0.5, 0.5)
        self.assertFalse(annotation.get_visible())
        click(1, 3)
        self.assertTrue(annotation.get_visible())
        self.assertEqual(annotation.get_text(), "ID: 42")

        connection_ids = output._location_info_connections[fig.canvas]
        output._clear_location_info()
        for connection_id in connection_ids:
            for callbacks in fig.canvas.callbacks.callbacks.values():
                self.assertNotIn(connection_id, callbacks)
        plt.close(fig)

    def test_empty_click_only_dismisses_bubbles_on_same_figure(self):
        fig, axes = plt.subplots(1, 2)
        other_fig, other_axes = plt.subplots()
        output = verif.output.Standard(verif.metric.Mae())
        output.locinfo = True
        for ax, location_id in zip([*axes, other_axes], [1, 2, 3]):
            points = ax.scatter([1], [1])
            output._add_location_info(ax, points, [location_id])
            output._on_location_pick(SimpleNamespace(
                artist=points,
                mouseevent=SimpleNamespace(inaxes=ax, xdata=1, ydata=1),
                ind=np.array([0]),
            ))
        fig.canvas.draw()
        x, y = axes[0].transAxes.transform((0.05, 0.05))
        click = MouseEvent("button_press_event", fig.canvas, x, y, button=1)
        fig.canvas.callbacks.process("button_press_event", click)
        self.assertFalse(axes[0].texts[0].get_visible())
        self.assertFalse(axes[1].texts[0].get_visible())
        self.assertTrue(other_axes.texts[0].get_visible())
        output._clear_location_info()
        plt.close(fig)
        plt.close(other_fig)

    def test_location_info_score_decimal_places(self):
        fig, axes = plt.subplots()
        points = axes.scatter([1, 2, 3], [3, 4, 5])
        output = verif.output.Standard(verif.metric.Mae())
        output.locinfo = True
        output._add_location_info(axes, points, [1, 2, 3], scores=[0.012345, 1234, -0.9876])
        for index, expected in enumerate(("0.01", "1234.00", "-0.99")):
            event = SimpleNamespace(
                artist=points,
                mouseevent=SimpleNamespace(inaxes=axes, xdata=1, ydata=3),
                ind=np.array([index]),
            )
            fig.canvas.callbacks.process("pick_event", event)
            self.assertEqual(axes.texts[0].get_text(), "ID: %d\nscore: %s" % (index + 1, expected))
        output._clear_location_info()
        plt.close(fig)

    def test_map_location_info_observation_counts(self):
        for obs_range, expected in (
            (None, {3: 9, 13: 7, 41: 7}),
            ([0, 5], {3: 5, 13: 3, 41: 3}),
        ):
            with self.subTest(obs_range=obs_range):
                inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
                data = verif.data.Data(inputs=inputs, obs_range=obs_range)
                output = verif.output.Standard(verif.metric.Mae())
                output.locinfo = True
                with patch.object(output, "_save_plot"):
                    output.map(data)
                points, (axes, ids, counts, scores, elevations, events) = next(
                    iter(output._location_info_artists.items())
                )
                self.assertEqual(dict(zip(ids, counts)), expected)
                self.assertEqual(dict(zip(ids, elevations)), {3: 12, 13: 341, 41: 341})
                self.assertIsNone(events)
                np.testing.assert_array_equal(scores, points.get_array())
                for index, location_id in enumerate(ids):
                    event = SimpleNamespace(
                        artist=points,
                        mouseevent=SimpleNamespace(inaxes=axes, xdata=10, ydata=50),
                        ind=np.array([index]),
                    )
                    axes.figure.canvas.callbacks.process("pick_event", event)
                    self.assertEqual(
                        axes.texts[0].get_text(),
                        "ID: %s\nelev: %.8g m\nn obs-fcst: %d\nscore: %.2f"
                        % (location_id, elevations[index], expected[location_id], scores[index]),
                    )
                output._clear_location_info()
                plt.close(axes.figure)

    def test_map_location_info_counts_common_pairs(self):
        inputs = [
            verif.input.get_input("verif/tests/files/file1.txt"),
            verif.input.get_input("verif/tests/files/file2.txt"),
        ]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Rmse())
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        self.assertEqual(len(output._location_info_artists), 2)
        for axes, ids, counts, scores, elevations, events in output._location_info_artists.values():
            self.assertEqual(dict(zip(ids, counts)), {41: 3})
        output._clear_location_info()
        plt.close(axes.figure)

    def test_map_minimum_observation_and_pair_counts(self):
        cases = (
            (8, None, {3, 13, 41}, ()),
            (9, None, {3}, ("Id=13, nobs=8;", "Id=41, nobs=8;")),
            (None, 8, {3}, ("Id=13, nscore=7;", "Id=41, nscore=7;")),
            (9, 8, {3}, ("Id=13, nobs=8, nscore=7;", "Id=41, nobs=8, nscore=7;")),
            (10, None, set(), ("Id=3, nobs=9;",)),
        )
        for nminobs, nminscore, expected_ids, messages in cases:
            with self.subTest(nminobs=nminobs, nminscore=nminscore):
                inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
                data = verif.data.Data(inputs=inputs)
                output = verif.output.Standard(verif.metric.Mae())
                output.nminobs = nminobs
                output.nminscore = nminscore
                output.locinfo = True
                output.show_missing = True
                with patch.object(output, "_save_plot"), patch("sys.stdout", new_callable=StringIO) as log:
                    output.map(data)
                axes = plt.gcf().axes[0]
                self.assertEqual(len(axes.lines[0].get_xdata()), 0)
                if expected_ids:
                    points, (_, ids, counts, scores, elevations, events) = next(
                        iter(output._location_info_artists.items())
                    )
                    self.assertEqual(set(ids), expected_ids)
                    self.assertEqual(len(points.get_offsets()), len(expected_ids))
                else:
                    self.assertFalse(output._location_info_artists)
                for message in messages:
                    self.assertIn(message, log.getvalue())
                output._clear_location_info()
                plt.close(axes.figure)

    def test_map_minimum_counts_require_available_fields(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Mae())
        output.nminobs = 1
        with patch.object(data, "has_obs", return_value=False), self.assertRaises(SystemExit):
            output.map(data)
        output.nminobs = None
        output.nminscore = 1
        with patch.object(data, "has_obs_fcst", return_value=False), self.assertRaises(SystemExit):
            output.map(data)
        plt.close("all")

    def test_other_map_metric_has_observation_count(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Obs())
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(iter(output._location_info_artists.items()))
        self.assertEqual(dict(zip(ids, counts)), {3: 9, 13: 7, 41: 7})
        event = SimpleNamespace(
            artist=points,
            mouseevent=SimpleNamespace(inaxes=axes, xdata=10, ydata=50),
            ind=np.array([0]),
        )
        axes.figure.canvas.callbacks.process("pick_event", event)
        self.assertEqual(
            axes.texts[0].get_text(), "ID: %s\nelev: %.8g m\nn obs-fcst: %d\nscore: %.2f"
            % (ids[0], elevations[0], counts[0], scores[0])
        )
        output._clear_location_info()
        plt.close(axes.figure)

    def test_within_map_shows_score(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Within())
        output.thresholds = np.array([3])
        output.bin_type = "above"
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(iter(output._location_info_artists.items()))
        self.assertEqual(dict(zip(ids, counts)), {3: 9, 13: 7, 41: 7})
        index = list(ids).index(3)
        self.assertAlmostEqual(scores[index], 100 / 9)
        event = SimpleNamespace(
            artist=points,
            mouseevent=SimpleNamespace(inaxes=axes, xdata=10, ydata=50),
            ind=np.array([index]),
        )
        axes.figure.canvas.callbacks.process("pick_event", event)
        self.assertIsNone(events)
        self.assertEqual(axes.texts[0].get_text(), "ID: 3\nelev: 12 m\nn obs-fcst: 9\nscore: 11.11")
        output._clear_location_info()
        plt.close(axes.figure)

    def test_within_map_multiple_thresholds(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Within())
        output.thresholds = np.array([3, 5])
        output.bin_type = "above"
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(iter(output._location_info_artists.items()))
        index = list(ids).index(41)
        self.assertAlmostEqual(scores[index], 100 * (5 / 7 + 2 / 7) / 2)
        self.assertEqual(scores[index], points.get_array()[index])
        output._clear_location_info()
        plt.close(axes.figure)

    def test_contingency_map_shows_observed_events(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Hit())
        output.thresholds = np.array([3])
        output.bin_type = "above"
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(
            iter(output._location_info_artists.items())
        )
        index = list(ids).index(3)
        self.assertEqual(counts[index], 9)
        self.assertEqual(events[index], [("", 5)])
        event = SimpleNamespace(
            artist=points,
            mouseevent=SimpleNamespace(inaxes=axes, xdata=10, ydata=50),
            ind=np.array([index]),
        )
        axes.figure.canvas.callbacks.process("pick_event", event)
        self.assertEqual(
            axes.texts[0].get_text(),
            "ID: 3\nelev: 12 m\nn obs-fcst: 9\nn observed events: 5\nscore: 1.00",
        )
        output._clear_location_info()
        plt.close(axes.figure)

    def test_contingency_map_minimum_observed_events(self):
        for minimum, expected_ids in ((3, {3, 13, 41}), (4, {3}), (5, {3}), (6, set())):
            for interactive in (True, False):
                with self.subTest(minimum=minimum, interactive=interactive):
                    inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
                    data = verif.data.Data(inputs=inputs)
                    output = verif.output.Standard(verif.metric.Hit())
                    output.thresholds = np.array([3])
                    output.bin_type = "above"
                    output.nminobsevent = minimum
                    output.locinfo = interactive
                    output.filename = None if interactive else "unused.png"
                    output.show_missing = True
                    with patch.object(output, "_save_plot"), patch("sys.stdout", new_callable=StringIO) as log:
                        output.map(data)
                    axes = plt.gcf().axes[0]
                    self.assertEqual(len(axes.collections[0].get_offsets()), len(expected_ids))
                    self.assertEqual(len(axes.lines[0].get_xdata()), 0)
                    if interactive and expected_ids:
                        _, ids, _, _, _, events = next(iter(output._location_info_artists.values()))
                        self.assertEqual(set(ids), expected_ids)
                        self.assertTrue(all(count >= minimum for matches in events for _, count in matches))
                    if minimum > 3:
                        self.assertIn("Id=13, nobsevent=3;", log.getvalue())
                        self.assertIn("Id=41, nobsevent=3;", log.getvalue())
                    output._clear_location_info()
                    plt.close(axes.figure)

    def test_map_minimum_observed_events_ignored(self):
        for metric, thresholds, nminscore, expected_count in (
            (verif.metric.Hit(), [3, 5], None, 3),
            (verif.metric.Hit(), [3, 5], 8, 1),
            (verif.metric.Mae(), [3], None, 3),
        ):
            with self.subTest(metric=metric, nminscore=nminscore):
                inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
                data = verif.data.Data(inputs=inputs)
                output = verif.output.Standard(metric)
                output.thresholds = np.array(thresholds)
                output.nminobsevent = 100
                output.nminscore = nminscore
                with patch.object(output, "_save_plot"), patch("verif.util.warning") as warning:
                    output.map(data)
                warning.assert_called_once()
                self.assertIn("-nminobsevent is ignored", warning.call_args.args[0])
                axes = plt.gcf().axes[0]
                self.assertEqual(len(axes.collections[0].get_offsets()), expected_count)
                plt.close(axes.figure)

    def test_contingency_map_event_counts_for_multiple_intervals(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Hit())
        output.thresholds = np.array([3, 5])
        output.bin_type = "above"
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(
            iter(output._location_info_artists.items())
        )
        index = list(ids).index(3)
        self.assertEqual([count for _, count in events[index]], [5, 3])
        self.assertNotEqual(events[index][0][0], events[index][1][0])
        output._clear_location_info()
        plt.close(axes.figure)

    def test_location_info_omits_missing_elevation(self):
        fig, axes = plt.subplots()
        points = axes.scatter([1], [3])
        output = verif.output.Standard(verif.metric.Mae())
        output.locinfo = True
        output._add_location_info(axes, points, [42], elevations=[np.nan])
        event = SimpleNamespace(
            artist=points,
            mouseevent=SimpleNamespace(inaxes=axes, xdata=1, ydata=3),
            ind=np.array([0]),
        )
        fig.canvas.callbacks.process("pick_event", event)
        self.assertEqual(axes.texts[0].get_text(), "ID: 42")
        output._clear_location_info()
        plt.close(fig)

    def test_map_without_obs_fcst_has_no_counts(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.Standard(verif.metric.Obs())
        output.locinfo = True
        with patch.object(data, "has_obs_fcst", return_value=False), patch.object(output, "_save_plot"):
            output.map(data)
        points, (axes, ids, counts, scores, elevations, events) = next(iter(output._location_info_artists.items()))
        self.assertIsNone(counts)
        np.testing.assert_array_equal(scores, points.get_array())
        output._clear_location_info()
        plt.close(axes.figure)

    def test_obsfcst_map_shows_plotted_value(self):
        inputs = [verif.input.get_input("verif/tests/files/file3.txt")]
        data = verif.data.Data(inputs=inputs)
        output = verif.output.ObsFcst()
        output.locinfo = True
        with patch.object(output, "_save_plot"):
            output.map(data)
        self.assertEqual(len(output._location_info_artists), 2)
        for points, (axes, ids, counts, scores, elevations, events) in output._location_info_artists.items():
            np.testing.assert_array_equal(scores, points.get_array())
            event = SimpleNamespace(
                artist=points,
                mouseevent=SimpleNamespace(inaxes=axes, xdata=10, ydata=50),
                ind=np.array([0]),
            )
            axes.figure.canvas.callbacks.process("pick_event", event)
            self.assertEqual(
                axes.texts[0].get_text(), "ID: %s\nelev: %.8g m\nscore: %.2f"
                % (ids[0], elevations[0], scores[0])
            )
        output._clear_location_info()
        plt.close(axes.figure)


class TestStandard(unittest.TestCase):
    def _get(self):
        inputs = [
            verif.input.get_input(file)
            for file in ["examples/raw.txt", "examples/kf.txt"]
        ]
        data = verif.data.Data(inputs=inputs)
        metric = verif.metric.Mae()
        output = verif.output.Standard(metric)
        return data, output

    def test_leadtime(self):
        data, output = self._get()
        x, y, _, _, _ = output._get_x_y(data, verif.axis.Leadtime())
        lt = data.leadtimes
        np.testing.assert_array_equal(x, lt)
        self.assertEqual(2, y.shape[1])
        self.assertEqual(len(lt), y.shape[0])

    def test_location(self):
        data, output = self._get()
        for ax in [
            verif.axis.Location(),
            verif.axis.Lat(),
            verif.axis.Lon(),
            verif.axis.Elev(),
        ]:
            x, y, _, _, _ = output._get_x_y(data, verif.axis.Location())
            loc = data.locations
            self.assertEqual(len(loc), len(x))
            self.assertEqual(2, y.shape[1])
            self.assertEqual(len(loc), y.shape[0])

    def test_year(self):
        data, output = self._get()
        x, y, _, _, _ = output._get_x_y(data, verif.axis.Year())
        # There should only be one year in this dataset
        self.assertEqual(1, len(x))
        self.assertEqual(1, y.shape[0])
        # The date represents the first day of the year:
        self.assertEqual(20120101, verif.util.datenum_to_date(x[0]))
        self.assertEqual(2, y.shape[1])

    def test_month(self):
        data, output = self._get()
        x, y, _, _, _ = output._get_x_y(data, verif.axis.Month())
        # There should be three months in this dataset
        self.assertEqual(3, len(x))
        self.assertEqual(3, y.shape[0])
        # The dates represents the first day of the months:
        self.assertEqual(20120101, verif.util.datenum_to_date(x[0]))
        self.assertEqual(20120201, verif.util.datenum_to_date(x[1]))
        self.assertEqual(20120301, verif.util.datenum_to_date(x[2]))
        self.assertEqual(2, y.shape[1])

    def test_time(self):
        data, output = self._get()
        x, y, _, _, _ = output._get_x_y(data, verif.axis.Time())
        # 20120101 to 20120301
        self.assertEqual(61, len(x))
        self.assertEqual(61, y.shape[0])
        self.assertEqual(20120101, verif.util.datenum_to_date(x[0]))
        self.assertEqual(20120102, verif.util.datenum_to_date(x[1]))
        self.assertEqual(20120301, verif.util.datenum_to_date(x[-1]))
        self.assertEqual(2, y.shape[1])

    def test_no(self):
        # Collapse all data into one number
        data, output = self._get()
        x, y, _, _, _ = output._get_x_y(data, verif.axis.No())
        self.assertEqual(1, len(x))
        self.assertEqual(1, y.shape[0])
        self.assertEqual(2, y.shape[1])


class NameTest(unittest.TestCase):
    def test_valid(self):
        outputs = [x[1] for x in verif.output.get_all() if x[1].is_valid]
        for output in outputs:
            self.assertTrue(output.name != "")
            self.assertTrue(output.description != "")


if __name__ == "__main__":
    unittest.main()
